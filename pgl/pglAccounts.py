################################################################
#   filename: pglAccounts.py
#    purpose: Database accounts, groups, permissions and QA flags
#         by: JLG
#       date: December 26, 2026
################################################################

###########
# Imports #
###########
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
        ("pgl_set_qa", "bigint, text, text, text"),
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
        ("session", "SELECT"), ("session_qa", "SELECT, INSERT"), ("sign_in_logins", "SELECT, INSERT, UPDATE, DELETE"),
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
    QA_STATES = ("done", "issue", "passed", "cleared")
    # what each permission lets an account do, for lists and the Accounts page
    PERMISSION_DESCRIPTIONS = {
        "view": "Read sessions, datasets, pipelines, plans and runs",
        "edit": "Save sessions, datasets, plans and pipelines, and start runs",
        "remove": "Delete, restore or remove sessions and datasets, and delete pipelines and plans",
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
    # QA flags on sessions (session.setQA, session.getQA)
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
    @classmethod
    def _setQA(cls, session, state, comment=""):
        """session.setQA: flag the session's QA. True if it was flagged."""
        from .pglDatabase import pglDatabase
        if state not in cls.QA_STATES:
            pglMessages.warning(f"QA states are {', '.join(cls.QA_STATES)}, not {state!r}, e.g. session.setQA('done').")
            return False
        if comment is not None and not isinstance(comment, str):
            pglMessages.warning("comment must be a string, e.g. session.setQA('issue', 'Run 3 has no eye data').")
            return False
        postgres, reference = cls._sessionPostgres(session, "set the session's QA")
        if postgres is None: return False
        settings = pglDatabase.getSettings(settingsName=reference["databaseName"])
        return cls._setQAFor(postgres, reference["sessionID"], state, comment, settings.creatorName() if settings is not None else "")

    # =====================================================================
    @classmethod
    def _setQAFor(cls, postgres, sessionID, state, comment, username, *, sslRootCert=None):
        """Flag the QA of the session of checkpoint sessionID (username: who, for the shared login). True if it was flagged; a warning if not."""
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return False
                connection.execute(sql.SQL("SELECT {}(%s, %s, %s, %s)").format(cls._function(postgres, "pgl_set_qa")), (sessionID, state, comment or "", username))
        except psycopg.errors.UndefinedFunction:
            pglMessages.warning("Could not set the session's QA: this database has no QA flags yet. Apply its pending migrations (Update schema in the database viewer, or pglDatabase.applyMigrations()) and try again.")
            return False
        except psycopg.Error as error:
            pglMessages.warning(f"Could not set the session's QA. {cls._problem(error)}")
            return False
        return True

    # =====================================================================
    @classmethod
    def _getQA(cls, session):
        """session.getQA: the session's QA state and its flags."""
        postgres, reference = cls._sessionPostgres(session, "read the session's QA")
        if postgres is None: return None
        history = cls._readQAHistory(postgres, reference["sessionID"])
        if history is None: return None
        latest = history[-1] if history else {}
        return dict(state=latest.get("state"), comment=latest.get("comment", ""), setBy=latest.get("setBy"), setAt=latest.get("setAt"), history=history)

    # =====================================================================
    @classmethod
    def _readQAHistory(cls, postgres, sessionID, *, sslRootCert=None):
        """Every QA flag of the session of checkpoint sessionID, oldest first (dicts: state, comment, setBy, setAt, sessionID); None with a warning."""
        schema = postgres.databaseSchema
        try:
            with cls._accountConnection(postgres, sslRootCert=sslRootCert) as connection:
                if connection is None: return None
                rows = connection.execute(sql.SQL(
                    "SELECT flag.state, flag.comment, author.username, flag.created_at, flag.session_id FROM {} AS flag "
                    "JOIN {} AS author ON author.user_id = flag.created_by WHERE flag.root_session_id = {}(%s) ORDER BY flag.qa_id").format(
                    sql.Identifier(schema, "session_qa"), sql.Identifier(schema, "users"), cls._function(postgres, "pgl_qa_root")), (sessionID,)).fetchall()
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedFunction):
            return []
        except psycopg.Error as error:
            pglMessages.warning(f"Could not read the session's QA. {cls._problem(error)}")
            return None
        return [dict(state=state, comment=comment or "", setBy=author, setAt=created, sessionID=checkpoint) for state, comment, author, created, checkpoint in rows]

    # =====================================================================
    @classmethod
    def _readQAStates(cls, postgres, connection=None):
        """Each checkpoint's QA state, for the viewer: {sessionID: dict(state, comment, setBy, setAt)} for every checkpoint whose session
        has flags; {} on a database without them. Uses connection, else a connection of its own."""
        if connection is None:
            with cls._accountConnection(postgres) as connection:
                return cls._readQAStates(postgres, connection) if connection is not None else {}
        schema = postgres.databaseSchema
        try:
            with connection.transaction():
                # pgl_qa_root is worked out only when there are flags
                rows = connection.execute(sql.SQL(
                    "SELECT checkpoint.session_id, latest.state, latest.comment, latest.created_by_username, latest.created_at "
                    "FROM {} AS checkpoint JOIN {} AS latest ON latest.root_session_id = {}(checkpoint.session_id) "
                    "WHERE checkpoint.removed_at IS NULL AND EXISTS (SELECT 1 FROM {})").format(
                    sql.Identifier(schema, "session"), sql.Identifier(schema, "session_qa_current"), cls._function(postgres, "pgl_qa_root"),
                    sql.Identifier(schema, "session_qa"))).fetchall()
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedFunction, psycopg.errors.InsufficientPrivilege):
            return {}
        return {sessionID: dict(state=state, comment=comment or "", setBy=author, setAt=created) for sessionID, state, comment, author, created in rows}

    # =====================================================================
    @classmethod
    def _printQA(cls, postgres, sessionID):
        """Print the QA flags of the session of checkpoint sessionID, latest first (the viewer's session summary); nothing if it has none."""
        history = cls._readQAHistory(postgres, sessionID) or []
        for index, flag in enumerate(reversed(history)):
            when = f"{flag['setAt']:%b} {flag['setAt'].day}, {flag['setAt'].year}  {flag['setAt']:%H:%M}" if flag["setAt"] is not None else "?"
            if index == 0: pglMessages.print()
            pglMessages.print(f"  {'QA' if index == 0 else '  '} : {flag['state']}" + (f" — {flag['comment']}" if flag["comment"] else "") + f"  ({flag['setBy']}, {when}" +
                              (f", on checkpoint {flag['sessionID']}" if flag["sessionID"] != sessionID else "") + ")")
