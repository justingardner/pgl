-- 0029_accounts.sql
-- Accounts, groups and permissions (pglAccounts.py).
--
-- An account is a PostgreSQL login with a name. The database's shared application login (pgl_app
-- by default) is an account too, marked shared: whoever uses it says who they are with their
-- settings' username, as before. Every other account logs in as itself, and what it saves is
-- recorded as saved by that account whatever username a client sends.
--
-- What an account may do comes from its groups. A group holds some of a fixed set of permissions:
--   view      read sessions, datasets, pipelines, plans and runs
--   edit      save sessions, checkpoints, datasets, plans and pipelines, and start runs
--   remove    delete, restore or remove sessions and datasets, and delete pipelines and plans
--   qa        mark a session's QA done, or report an issue
--   qaManage  pass a session's QA, or clear its flags
--   accounts  create and change accounts and groups, and reset passwords
-- PostgreSQL enforces them: view and edit are table privileges (pglDatabase._grantApplicationAccess
-- grants them to the capability roles below), remove is checked by triggers here, and qa, qaManage
-- and accounts by the functions that do those things.
--
-- These tables are the record of accounts, groups and who is in which. PostgreSQL roles carry them
-- out, named after the database (current_database(), e.g. pgl):
--   <db>_login          every account is a member: lets it connect and see its own account
--   <db>_can_<perm>     one per permission (lower case: <db>_can_qamanage); all but view include view
--   <db>_group_<id>     one per group, a member of its permissions' roles
--   <db>_user_<name>    one per account other than the shared one, a member of its groups' roles
--   <db>_run_<runID>    a temporary login for one pipeline run, acting as the account that started it
--   <db>_accounts       owns the functions that change accounts (it may create roles); never logs in
-- pgl_sync_account_roles brings the roles in line with the tables. The functions that change
-- accounts call it, and so does schema setup (pglAccounts._prepareAccounts), which also creates the
-- roles that are not per group or per account and hands the functions to <db>_accounts.
--
-- Passwords never reach the server in plain text: clients send a SCRAM verifier (libpq's
-- PQencryptPasswordConn), and the functions refuse anything else.
--
-- The migration runner supplies the transaction and search_path. Functions here keep the
-- search_path in force when they are created, with pg_temp last so that temporary tables cannot
-- stand in for these.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

-- ============================================================================
-- Tables
-- ============================================================================

CREATE FUNCTION pgl_permissions()
RETURNS text[]
LANGUAGE sql
IMMUTABLE
SET search_path FROM CURRENT
AS $$ SELECT ARRAY['view', 'edit', 'remove', 'qa', 'qaManage', 'accounts']::text[] $$;

CREATE TABLE account_groups (
    group_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE CHECK (btrim(name) <> '' AND name = btrim(name) AND length(name) <= 60),
    description text,
    permissions text[] NOT NULL DEFAULT ARRAY[]::text[] CHECK (permissions <@ pgl_permissions() AND array_position(permissions, NULL) IS NULL),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp()
);

CREATE TABLE accounts (
    account_name text PRIMARY KEY CHECK (length(account_name) BETWEEN 1 AND 63),
    role_name text NOT NULL UNIQUE,
    -- the database's shared application login
    shared boolean NOT NULL DEFAULT false,
    -- who this account's saves are recorded as (users.username is the account name); none for the shared login
    user_id bigint UNIQUE REFERENCES users(user_id),
    display_name text,
    email text CHECK (email IS NULL OR email ~ '^[^@[:space:]]+@[^@[:space:]]+$'),
    -- set when an admin chose the password: the account is asked to choose its own
    must_change_password boolean NOT NULL DEFAULT false,
    disabled_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    -- the PostgreSQL login that created it
    created_by text NOT NULL DEFAULT session_user,
    last_seen_at timestamptz,

    CONSTRAINT accounts_name_check CHECK (shared OR account_name ~ '^[a-z][a-z0-9_.-]{0,29}$'),
    CONSTRAINT accounts_user_check CHECK (shared = (user_id IS NULL))
);

CREATE UNIQUE INDEX accounts_one_shared ON accounts (shared) WHERE shared;

CREATE TABLE account_group_members (
    account_name text NOT NULL REFERENCES accounts(account_name) ON DELETE CASCADE,
    group_id bigint NOT NULL REFERENCES account_groups(group_id) ON DELETE CASCADE,
    added_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    PRIMARY KEY (account_name, group_id)
);

CREATE INDEX account_group_members_group ON account_group_members (group_id);

-- one row: the group new accounts join when none is given
CREATE TABLE account_settings (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    default_group_id bigint REFERENCES account_groups(group_id) ON DELETE SET NULL
);

-- temporary logins for pipeline runs (pglActionRunner): a run gets one instead of the password of
-- whoever started it; it ends with the run, or expires
CREATE TABLE run_logins (
    role_name text PRIMARY KEY,
    account_name text NOT NULL REFERENCES accounts(account_name) ON DELETE CASCADE,
    run_id bigint NOT NULL REFERENCES action_runs(run_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    expires_at timestamptz NOT NULL,
    ended_at timestamptz
);

CREATE INDEX run_logins_account ON run_logins (account_name);

INSERT INTO account_groups (name, description, permissions) VALUES
    ('Admins', 'Everything, including accounts and groups', ARRAY['view', 'edit', 'remove', 'qa', 'qaManage', 'accounts']),
    ('Managers', 'Everything except accounts and groups', ARRAY['view', 'edit', 'remove', 'qa', 'qaManage']),
    ('Research assistants', 'View, save and run, and mark QA', ARRAY['view', 'edit', 'qa']),
    ('Viewers', 'View only', ARRAY['view']);

INSERT INTO account_settings (default_group_id)
SELECT group_id FROM account_groups WHERE name = 'Viewers';

-- ============================================================================
-- Who is logged in, and what they may do
-- ============================================================================

-- ++++++++++++++++++++++++++++++ pgl_role_name +++++++++++++++++++++++++++++++
-- The role for kind ('login', 'accounts', 'can', 'group', 'user' or 'run') and name in this database.
CREATE FUNCTION pgl_role_name(kind text, item text)
RETURNS text
LANGUAGE plpgsql
STABLE
SET search_path FROM CURRENT
AS $$
DECLARE
    roleName text := current_database() || '_' || kind || CASE WHEN item IS NULL THEN '' ELSE '_' || item END;
BEGIN
    IF octet_length(roleName) > 63 THEN
        RAISE EXCEPTION 'The role name % is longer than PostgreSQL allows (63 bytes); use a shorter name', roleName;
    END IF;
    RETURN roleName;
END;
$$;

-- ++++++++++++++++++++++++++++++ pgl_account_of ++++++++++++++++++++++++++++++
-- The account a PostgreSQL login belongs to: its own, or for a run login the account that started the run.
CREATE FUNCTION pgl_account_of(login text)
RETURNS text
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    SELECT COALESCE((SELECT account.account_name FROM accounts AS account WHERE account.role_name = login),
                    (SELECT run.account_name FROM run_logins AS run WHERE run.role_name = login))
$$;

-- +++++++++++++++++++++++++++ pgl_account_user_id ++++++++++++++++++++++++++++
-- Who the logged-in account's saves are recorded as; none for the shared login and for logins that are not accounts.
CREATE FUNCTION pgl_account_user_id()
RETURNS bigint
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    SELECT account.user_id FROM accounts AS account
    WHERE account.account_name = pgl_account_of(session_user::text) AND NOT account.shared
$$;

-- ++++++++++++++++++++++++++++ pgl_has_permission ++++++++++++++++++++++++++++
CREATE FUNCTION pgl_has_permission(permission text)
RETURNS boolean
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    capability text;
BEGIN
    IF permission IS NULL OR NOT permission = ANY (pgl_permissions()) THEN
        RAISE EXCEPTION 'Unknown permission %; permissions are %', quote_nullable(permission), array_to_string(pgl_permissions(), ', ');
    END IF;

    -- the administrator (pgl_admin) may do anything
    IF (SELECT rolsuper FROM pg_roles WHERE rolname = session_user) THEN
        RETURN true;
    END IF;

    capability := pgl_role_name('can', lower(permission));
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = capability) THEN
        RETURN false;
    END IF;

    RETURN pg_has_role(session_user, capability, 'USAGE');
END;
$$;

-- ++++++++++++++++++++++++++ pgl_require_permission ++++++++++++++++++++++++++
-- Stop, saying which permission is missing, unless the logged-in account has it. purpose completes "needed to ...".
CREATE FUNCTION pgl_require_permission(permission text, purpose text)
RETURNS void
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    IF NOT pgl_has_permission(permission) THEN
        RAISE EXCEPTION 'The account % does not have the % permission, which is needed to %.',
            COALESCE(pgl_account_of(session_user::text), session_user::text), permission, purpose
            USING ERRCODE = 'insufficient_privilege',
                  HINT = 'Ask an admin to add the account to a group with that permission (Accounts in the database viewer).';
    END IF;
END;
$$;

-- +++++++++++++++++++++++++++++ pgl_my_account +++++++++++++++++++++++++++++++
-- The logged-in account: its name, whether it is the shared login or a run login, its groups and permissions.
CREATE FUNCTION pgl_my_account()
RETURNS TABLE (account_name text, display_name text, email text, shared boolean, run_login boolean,
               groups text[], permissions text[], must_change_password boolean)
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    SELECT account.account_name, account.display_name, account.email, account.shared,
           account.role_name <> session_user::text,
           COALESCE((SELECT array_agg(grouped.name ORDER BY grouped.name)
                     FROM account_group_members AS member JOIN account_groups AS grouped USING (group_id)
                     WHERE member.account_name = account.account_name), ARRAY[]::text[]),
           ARRAY(SELECT permission FROM unnest(pgl_permissions()) AS permission WHERE pgl_has_permission(permission)),
           account.must_change_password
    FROM accounts AS account
    WHERE account.account_name = pgl_account_of(session_user::text)
$$;

-- ++++++++++++++++++++++++++++++ pgl_note_seen +++++++++++++++++++++++++++++++
-- Record that the logged-in account is using the database (at most every five minutes).
CREATE FUNCTION pgl_note_seen()
RETURNS void
LANGUAGE sql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    UPDATE accounts SET last_seen_at = statement_timestamp()
    WHERE account_name = pgl_account_of(session_user::text)
      AND (last_seen_at IS NULL OR last_seen_at < statement_timestamp() - interval '5 minutes')
$$;

-- ============================================================================
-- Keeping the roles in step with the tables
-- ============================================================================

-- ++++++++++++++++++++++++++ pgl_is_direct_member ++++++++++++++++++++++++++++
CREATE FUNCTION pgl_is_direct_member(member_name text, parent_name text)
RETURNS boolean
LANGUAGE sql
STABLE
SET search_path FROM CURRENT
AS $$
    SELECT EXISTS (
        SELECT 1 FROM pg_auth_members AS membership
        JOIN pg_roles AS child ON child.oid = membership.member
        JOIN pg_roles AS granted ON granted.oid = membership.roleid
        WHERE child.rolname = member_name AND granted.rolname = parent_name)
$$;

-- +++++++++++++++++++++++++ pgl_sync_account_roles +++++++++++++++++++++++++++
-- Make the roles match the tables: one role per group holding its permissions, each account in its
-- groups' roles and able to log in unless disabled, and no run logins that have ended or expired.
CREATE FUNCTION pgl_sync_account_roles()
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    loginRole text := pgl_role_name('login', NULL);
    groupPrefix text := pgl_role_name('group', NULL) || '_';
    groupRow record;
    accountRow record;
    permission text;
    capability text;
    groupRole text;
    wanted boolean;
    canLogin boolean;
    stale text;
BEGIN
    -- each group's role, holding exactly the group's permissions
    FOR groupRow IN SELECT group_id, permissions FROM account_groups LOOP
        groupRole := pgl_role_name('group', groupRow.group_id::text);
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = groupRole) THEN
            EXECUTE format('CREATE ROLE %I NOLOGIN', groupRole);
        END IF;
        FOREACH permission IN ARRAY pgl_permissions() LOOP
            capability := pgl_role_name('can', lower(permission));
            wanted := permission = ANY (groupRow.permissions);
            IF wanted AND NOT pgl_is_direct_member(groupRole, capability) THEN
                EXECUTE format('GRANT %I TO %I', capability, groupRole);
            ELSIF NOT wanted AND pgl_is_direct_member(groupRole, capability) THEN
                EXECUTE format('REVOKE %I FROM %I', capability, groupRole);
            END IF;
        END LOOP;
    END LOOP;

    -- the roles of groups that were deleted
    FOR stale IN
        SELECT role.rolname FROM pg_roles AS role
        WHERE left(role.rolname, length(groupPrefix)) = groupPrefix
          AND substr(role.rolname, length(groupPrefix) + 1) ~ '^[0-9]+$'
          AND NOT EXISTS (SELECT 1 FROM account_groups AS grouped
                          WHERE grouped.group_id::text = substr(role.rolname, length(groupPrefix) + 1))
    LOOP
        EXECUTE format('DROP ROLE %I', stale);
    END LOOP;

    -- each account: in the login role and exactly its groups' roles, and able to log in unless disabled
    FOR accountRow IN SELECT account_name, role_name, shared, disabled_at FROM accounts LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = accountRow.role_name) THEN
            -- e.g. a database restored onto another server: an admin sets a new password to let it log in
            EXECUTE format('CREATE ROLE %I NOLOGIN', accountRow.role_name);
        END IF;

        IF NOT pgl_is_direct_member(accountRow.role_name, loginRole) THEN
            EXECUTE format('GRANT %I TO %I', loginRole, accountRow.role_name);
        END IF;

        FOR groupRole IN
            SELECT granted.rolname FROM pg_auth_members AS membership
            JOIN pg_roles AS child ON child.oid = membership.member
            JOIN pg_roles AS granted ON granted.oid = membership.roleid
            WHERE child.rolname = accountRow.role_name
              AND left(granted.rolname, length(groupPrefix)) = groupPrefix
              AND substr(granted.rolname, length(groupPrefix) + 1) !~ '[^0-9]'
              AND NOT EXISTS (SELECT 1 FROM account_group_members AS member
                              WHERE member.account_name = accountRow.account_name
                                AND member.group_id::text = substr(granted.rolname, length(groupPrefix) + 1))
        LOOP
            EXECUTE format('REVOKE %I FROM %I', groupRole, accountRow.role_name);
        END LOOP;

        FOR groupRole IN
            SELECT pgl_role_name('group', member.group_id::text) FROM account_group_members AS member
            WHERE member.account_name = accountRow.account_name
        LOOP
            IF NOT pgl_is_direct_member(accountRow.role_name, groupRole) THEN
                EXECUTE format('GRANT %I TO %I', groupRole, accountRow.role_name);
            END IF;
        END LOOP;

        SELECT rolcanlogin INTO canLogin FROM pg_roles WHERE rolname = accountRow.role_name;
        IF accountRow.disabled_at IS NULL AND NOT canLogin THEN
            EXECUTE format('ALTER ROLE %I LOGIN', accountRow.role_name);
        ELSIF accountRow.disabled_at IS NOT NULL AND canLogin THEN
            EXECUTE format('ALTER ROLE %I NOLOGIN', accountRow.role_name);
        END IF;
    END LOOP;

    -- run logins that ended or expired, whose run is over (e.g. cancelled before it started), or whose account was disabled
    FOR stale IN
        SELECT run.role_name FROM run_logins AS run JOIN accounts AS starter USING (account_name)
        WHERE run.ended_at IS NOT NULL OR run.expires_at < statement_timestamp() OR starter.disabled_at IS NOT NULL
           OR EXISTS (SELECT 1 FROM action_runs AS ended WHERE ended.run_id = run.run_id AND ended.state IN ('succeeded', 'failed', 'cancelled'))
    LOOP
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = stale) THEN
                EXECUTE format('DROP ROLE %I', stale);
            END IF;
            DELETE FROM run_logins WHERE role_name = stale;
        EXCEPTION WHEN dependent_objects_still_exist OR object_in_use THEN
            -- tried again next time
            NULL;
        END;
    END LOOP;
END;
$$;

-- ============================================================================
-- Accounts
-- ============================================================================

-- ++++++++++++++++++++++++++++ pgl_check_verifier ++++++++++++++++++++++++++++
CREATE FUNCTION pgl_check_verifier(verifier text)
RETURNS void
LANGUAGE plpgsql
IMMUTABLE
SET search_path FROM CURRENT
AS $$
BEGIN
    IF verifier IS NULL OR verifier !~ '^SCRAM-SHA-256\$[0-9]+:[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+$' THEN
        RAISE EXCEPTION 'Passwords must be sent as a SCRAM-SHA-256 verifier, never in plain text';
    END IF;
END;
$$;

-- ++++++++++++++++++++++++++++ pgl_group_ids ++++++++++++++++++++++++++++++++
-- The groups named, or for none the default group; stops on a name that is not a group.
CREATE FUNCTION pgl_group_ids(names text[])
RETURNS bigint[]
LANGUAGE plpgsql
STABLE
SET search_path FROM CURRENT
AS $$
DECLARE
    unknown text;
BEGIN
    IF names IS NULL THEN
        RETURN ARRAY(SELECT default_group_id FROM account_settings WHERE default_group_id IS NOT NULL);
    END IF;
    SELECT string_agg(quote_nullable(requested.item), ', ') INTO unknown FROM unnest(names) AS requested(item)
    WHERE NOT EXISTS (SELECT 1 FROM account_groups AS grouped WHERE grouped.name = requested.item);
    IF unknown IS NOT NULL THEN
        RAISE EXCEPTION 'There is no group %', unknown USING ERRCODE = 'no_data_found';
    END IF;
    RETURN ARRAY(SELECT DISTINCT grouped.group_id FROM account_groups AS grouped WHERE grouped.name = ANY (names));
END;
$$;

-- ++++++++++++++++++++++++++ pgl_keep_own_accounts +++++++++++++++++++++++++++
-- Stop a change that would take away the accounts permission of the account making it.
CREATE FUNCTION pgl_keep_own_accounts()
RETURNS void
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    IF NOT pgl_has_permission('accounts') THEN
        RAISE EXCEPTION 'This would take away the accounts permission of the account making the change (%), so it was not made.',
            COALESCE(pgl_account_of(session_user::text), session_user::text)
            USING HINT = 'Ask another admin to make it, or make it with the database administrator login.';
    END IF;
END;
$$;

-- ++++++++++++++++++++++++++++ pgl_create_account ++++++++++++++++++++++++++++
-- A new account with a password an admin chose (it is asked to choose its own when it first logs in).
-- group_names NULL puts it in the default group.
CREATE FUNCTION pgl_create_account(new_name text, new_display_name text, new_email text, group_names text[], verifier text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    loginRole text;
    groupIDs bigint[];
    userID bigint;
BEGIN
    PERFORM pgl_require_permission('accounts', 'create accounts');
    IF new_name IS NULL OR new_name !~ '^[a-z][a-z0-9_.-]{0,29}$' THEN
        RAISE EXCEPTION 'Account names are 1 to 30 lower-case letters, digits, dots, dashes or underscores, starting with a letter (a SUNet ID, for example); % is not', quote_nullable(new_name)
            USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF EXISTS (SELECT 1 FROM accounts WHERE account_name = new_name) THEN
        RAISE EXCEPTION 'There is already an account %', new_name USING ERRCODE = 'unique_violation';
    END IF;
    loginRole := pgl_role_name('user', new_name);
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = loginRole) THEN
        RAISE EXCEPTION 'The database server already has a role % that is not an account here', loginRole;
    END IF;
    PERFORM pgl_check_verifier(verifier);
    groupIDs := pgl_group_ids(group_names);

    -- an earlier save under this username is now this account's
    INSERT INTO users (username, display_name) VALUES (new_name, NULLIF(btrim(new_display_name), ''))
    ON CONFLICT (username) DO NOTHING;
    SELECT user_id INTO userID FROM users WHERE username = new_name;

    EXECUTE format('CREATE ROLE %I LOGIN PASSWORD %L', loginRole, verifier);
    INSERT INTO accounts (account_name, role_name, user_id, display_name, email, must_change_password)
    VALUES (new_name, loginRole, userID, NULLIF(btrim(new_display_name), ''), NULLIF(btrim(new_email), ''), true);
    INSERT INTO account_group_members (account_name, group_id) SELECT new_name, unnest(groupIDs);
    PERFORM pgl_sync_account_roles();
END;
$$;

-- ++++++++++++++++++++++++++++ pgl_update_account ++++++++++++++++++++++++++++
-- Change an account's display name and email: an admin, or the account itself.
CREATE FUNCTION pgl_update_account(target text, new_display_name text, new_email text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    IF target IS DISTINCT FROM pgl_account_of(session_user::text) OR (SELECT shared FROM accounts WHERE account_name = target) THEN
        PERFORM pgl_require_permission('accounts', 'change other accounts');
    END IF;
    UPDATE accounts SET display_name = NULLIF(btrim(new_display_name), ''), email = NULLIF(btrim(new_email), '')
    WHERE account_name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no account %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
END;
$$;

-- ++++++++++++++++++++++++ pgl_set_account_password ++++++++++++++++++++++++++
-- An admin sets an account's password (a reset): the account is asked to choose its own when it next logs in.
-- For the shared login it is the new shared password, which everyone using it then needs.
CREATE FUNCTION pgl_set_account_password(target text, verifier text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    account accounts%ROWTYPE;
BEGIN
    PERFORM pgl_require_permission('accounts', 'reset passwords');
    PERFORM pgl_check_verifier(verifier);
    SELECT * INTO account FROM accounts WHERE account_name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no account %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    EXECUTE format('ALTER ROLE %I PASSWORD %L', account.role_name, verifier);
    UPDATE accounts SET must_change_password = NOT account.shared WHERE account_name = target;
    PERFORM pgl_sync_account_roles();
END;
$$;

-- ++++++++++++++++++++++++ pgl_change_my_password ++++++++++++++++++++++++++++
-- The logged-in account chooses its own password. The shared login's is changed by an admin.
CREATE FUNCTION pgl_change_my_password(verifier text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    account accounts%ROWTYPE;
BEGIN
    PERFORM pgl_check_verifier(verifier);
    SELECT * INTO account FROM accounts WHERE role_name = session_user::text;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Only an account can change its password; % is not one', session_user;
    END IF;
    IF account.shared THEN
        PERFORM pgl_require_permission('accounts', 'change the shared login''s password, which everyone using it then needs');
    END IF;
    EXECUTE format('ALTER ROLE %I PASSWORD %L', account.role_name, verifier);
    UPDATE accounts SET must_change_password = false WHERE account_name = account.account_name;
END;
$$;

-- +++++++++++++++++++++++++ pgl_set_account_enabled ++++++++++++++++++++++++++
-- Disable an account (its logins, and its runs' logins, stop working at once) or enable it again.
CREATE FUNCTION pgl_set_account_enabled(target text, enabled boolean)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    account accounts%ROWTYPE;
BEGIN
    PERFORM pgl_require_permission('accounts', 'disable or enable accounts');
    SELECT * INTO account FROM accounts WHERE account_name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no account %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    IF NOT enabled AND target = pgl_account_of(session_user::text) THEN
        RAISE EXCEPTION 'An account cannot disable itself (%); ask another admin', target;
    END IF;

    UPDATE accounts SET disabled_at = CASE WHEN enabled THEN NULL ELSE COALESCE(disabled_at, statement_timestamp()) END
    WHERE account_name = target;
    IF NOT enabled THEN
        UPDATE run_logins SET ended_at = statement_timestamp() WHERE account_name = target AND ended_at IS NULL;
    END IF;
    PERFORM pgl_sync_account_roles();

    IF NOT enabled THEN
        -- end its open connections, and those of its runs
        PERFORM pg_terminate_backend(activity.pid) FROM pg_stat_activity AS activity
        WHERE activity.usename = account.role_name
           OR activity.usename IN (SELECT role_name FROM run_logins WHERE account_name = target);
    END IF;
END;
$$;

-- ++++++++++++++++++++++++++ pgl_set_account_groups ++++++++++++++++++++++++++
CREATE FUNCTION pgl_set_account_groups(target text, group_names text[])
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    groupIDs bigint[];
BEGIN
    PERFORM pgl_require_permission('accounts', 'change the groups of accounts');
    IF NOT EXISTS (SELECT 1 FROM accounts WHERE account_name = target) THEN
        RAISE EXCEPTION 'There is no account %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    groupIDs := pgl_group_ids(COALESCE(group_names, ARRAY[]::text[]));
    DELETE FROM account_group_members WHERE account_name = target AND NOT group_id = ANY (groupIDs);
    INSERT INTO account_group_members (account_name, group_id) SELECT target, unnest(groupIDs)
    ON CONFLICT DO NOTHING;
    PERFORM pgl_sync_account_roles();
    PERFORM pgl_keep_own_accounts();
END;
$$;

-- ============================================================================
-- Groups
-- ============================================================================

-- +++++++++++++++++++++++++++++ pgl_check_permissions ++++++++++++++++++++++++
CREATE FUNCTION pgl_check_permissions(requested text[])
RETURNS text[]
LANGUAGE plpgsql
IMMUTABLE
SET search_path FROM CURRENT
AS $$
DECLARE
    unknown text;
BEGIN
    SELECT string_agg(quote_nullable(permission), ', ') INTO unknown FROM unnest(COALESCE(requested, ARRAY[]::text[])) AS permission
    WHERE permission IS NULL OR NOT permission = ANY (pgl_permissions());
    IF unknown IS NOT NULL THEN
        RAISE EXCEPTION 'Unknown permission %; permissions are %', unknown, array_to_string(pgl_permissions(), ', ')
            USING ERRCODE = 'invalid_parameter_value';
    END IF;
    -- in the usual order, each once
    RETURN ARRAY(SELECT permission FROM unnest(pgl_permissions()) AS permission WHERE permission = ANY (requested));
END;
$$;

-- +++++++++++++++++++++++++++++ pgl_create_group +++++++++++++++++++++++++++++
CREATE FUNCTION pgl_create_group(new_name text, new_permissions text[], new_description text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    PERFORM pgl_require_permission('accounts', 'create groups');
    IF new_name IS NULL OR btrim(new_name) = '' THEN
        RAISE EXCEPTION 'A group needs a name' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF EXISTS (SELECT 1 FROM account_groups WHERE name = btrim(new_name)) THEN
        RAISE EXCEPTION 'There is already a group %', btrim(new_name) USING ERRCODE = 'unique_violation';
    END IF;
    INSERT INTO account_groups (name, description, permissions)
    VALUES (btrim(new_name), NULLIF(btrim(new_description), ''), pgl_check_permissions(new_permissions));
    PERFORM pgl_sync_account_roles();
END;
$$;

-- +++++++++++++++++++++++++ pgl_set_group_permissions ++++++++++++++++++++++++
CREATE FUNCTION pgl_set_group_permissions(target text, new_permissions text[])
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    PERFORM pgl_require_permission('accounts', 'change the permissions of groups');
    UPDATE account_groups SET permissions = pgl_check_permissions(new_permissions) WHERE name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no group %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    PERFORM pgl_sync_account_roles();
    PERFORM pgl_keep_own_accounts();
END;
$$;

-- +++++++++++++++++++++++++++++ pgl_delete_group +++++++++++++++++++++++++++++
-- Its accounts leave it. The default group cannot be deleted.
CREATE FUNCTION pgl_delete_group(target text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    groupID bigint;
BEGIN
    PERFORM pgl_require_permission('accounts', 'delete groups');
    SELECT group_id INTO groupID FROM account_groups WHERE name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no group %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    IF EXISTS (SELECT 1 FROM account_settings WHERE default_group_id = groupID) THEN
        RAISE EXCEPTION 'The group % is the one new accounts join; choose another default group first', target;
    END IF;
    DELETE FROM account_groups WHERE group_id = groupID;
    PERFORM pgl_sync_account_roles();
    PERFORM pgl_keep_own_accounts();
END;
$$;

-- ++++++++++++++++++++++++++ pgl_set_default_group +++++++++++++++++++++++++++
CREATE FUNCTION pgl_set_default_group(target text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    groupID bigint;
BEGIN
    PERFORM pgl_require_permission('accounts', 'choose the group new accounts join');
    SELECT group_id INTO groupID FROM account_groups WHERE name = target;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no group %', quote_nullable(target) USING ERRCODE = 'no_data_found';
    END IF;
    UPDATE account_settings SET default_group_id = groupID;
END;
$$;

-- ============================================================================
-- Run logins
-- ============================================================================

-- ++++++++++++++++++++++++++ pgl_create_run_login ++++++++++++++++++++++++++++
-- A login for pipeline run run, acting as the logged-in account (the shared login too), for valid_seconds.
-- A run started again gets a new one. Returns the login's name.
CREATE FUNCTION pgl_create_run_login(run bigint, verifier text, valid_seconds integer)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    starter text := pgl_account_of(session_user::text);
    starterRole text;
    runRole text;
BEGIN
    PERFORM pgl_require_permission('edit', 'start pipeline runs');
    IF starter IS NULL THEN
        RAISE EXCEPTION 'Run logins act as an account, and % is not one; start the run with an account', session_user;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM action_runs WHERE run_id = run) THEN
        RAISE EXCEPTION 'There is no run %', run USING ERRCODE = 'no_data_found';
    END IF;
    IF valid_seconds IS NULL OR valid_seconds < 60 OR valid_seconds > 60 * 86400 THEN
        RAISE EXCEPTION 'A run login lasts between a minute and 60 days, not % seconds', valid_seconds USING ERRCODE = 'invalid_parameter_value';
    END IF;
    PERFORM pgl_check_verifier(verifier);
    SELECT role_name INTO starterRole FROM accounts WHERE account_name = starter;
    runRole := pgl_role_name('run', run::text);

    UPDATE run_logins SET ended_at = statement_timestamp() WHERE role_name = runRole AND ended_at IS NULL;
    PERFORM pgl_sync_account_roles();
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = runRole) THEN
        RAISE EXCEPTION 'The earlier login of run % is still in use; try again when it has stopped', run;
    END IF;

    EXECUTE format('CREATE ROLE %I LOGIN PASSWORD %L VALID UNTIL %L IN ROLE %I', runRole, verifier,
                   (statement_timestamp() + make_interval(secs => valid_seconds))::text, starterRole);
    INSERT INTO run_logins (role_name, account_name, run_id, expires_at)
    VALUES (runRole, starter, run, statement_timestamp() + make_interval(secs => valid_seconds));
    RETURN runRole;
END;
$$;

-- +++++++++++++++++++++++++++ pgl_end_run_login ++++++++++++++++++++++++++++++
-- Called by a run's login when the run ends: it can no longer log in from now on (its present connection carries on), and it is
-- removed the next time roles are synced (a role cannot be dropped while it is the one logged in).
CREATE FUNCTION pgl_end_run_login()
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    UPDATE run_logins SET ended_at = statement_timestamp() WHERE role_name = session_user::text AND ended_at IS NULL;
    IF FOUND THEN
        EXECUTE format('ALTER ROLE %I NOLOGIN', session_user);
    END IF;
END;
$$;

-- ============================================================================
-- What the Accounts page lists
-- ============================================================================

CREATE VIEW account_list AS
SELECT account.account_name, account.display_name, account.email, account.shared, account.disabled_at,
       account.must_change_password, account.created_at, account.created_by, account.last_seen_at,
       COALESCE((SELECT array_agg(grouped.name ORDER BY grouped.name)
                 FROM account_group_members AS member JOIN account_groups AS grouped USING (group_id)
                 WHERE member.account_name = account.account_name), ARRAY[]::text[]) AS groups,
       ARRAY(SELECT permission FROM unnest(pgl_permissions()) AS permission
             WHERE EXISTS (SELECT 1 FROM account_group_members AS member JOIN account_groups AS grouped USING (group_id)
                           WHERE member.account_name = account.account_name AND permission = ANY (grouped.permissions))) AS permissions
FROM accounts AS account;

CREATE VIEW account_group_list AS
SELECT grouped.group_id, grouped.name, grouped.description, grouped.permissions, grouped.created_at,
       EXISTS (SELECT 1 FROM account_settings AS setting WHERE setting.default_group_id = grouped.group_id) AS is_default,
       (SELECT count(*) FROM account_group_members AS member WHERE member.group_id = grouped.group_id) AS member_count
FROM account_groups AS grouped;

-- ============================================================================
-- Saves are recorded as the logged-in account's
-- ============================================================================

-- ++++++++++++++++++++++++++++ pgl_stamp_account +++++++++++++++++++++++++++++
-- On a table whose columns (the trigger's arguments) record who did something: when an account
-- other than the shared login sets one, record that account, whatever the client sent. updated_by
-- is set on every update.
CREATE FUNCTION pgl_stamp_account()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
DECLARE
    userID bigint := pgl_account_user_id();
    newRow jsonb;
    oldRow jsonb;
    stamped text;
    changes jsonb := '{}'::jsonb;
BEGIN
    IF userID IS NULL THEN
        RETURN NEW;
    END IF;
    newRow := to_jsonb(NEW);
    IF TG_OP = 'UPDATE' THEN
        oldRow := to_jsonb(OLD);
    END IF;
    FOREACH stamped IN ARRAY TG_ARGV LOOP
        IF newRow -> stamped IS NOT NULL AND newRow -> stamped <> 'null'::jsonb
           AND (TG_OP = 'INSERT' OR stamped = 'updated_by' OR newRow -> stamped IS DISTINCT FROM oldRow -> stamped) THEN
            changes := changes || jsonb_build_object(stamped, userID);
        END IF;
    END LOOP;
    IF changes <> '{}'::jsonb THEN
        NEW := jsonb_populate_record(NEW, changes);
    END IF;
    RETURN NEW;
END;
$$;

-- every table with such columns (all reference users); named to run before the tables' other triggers
DO $$
DECLARE
    stampedTable record;
BEGIN
    FOR stampedTable IN
        SELECT column_info.table_name, string_agg(quote_literal(column_info.column_name), ', ' ORDER BY column_info.column_name) AS stamped
        FROM information_schema.columns AS column_info
        JOIN information_schema.tables AS table_info USING (table_schema, table_name)
        WHERE column_info.table_schema = current_schema() AND table_info.table_type = 'BASE TABLE'
          AND column_info.data_type = 'bigint'
          AND column_info.column_name IN ('created_by', 'updated_by', 'registered_by', 'deleted_by', 'removed_by')
        GROUP BY column_info.table_name
    LOOP
        EXECUTE format('CREATE TRIGGER a_pgl_stamp_account BEFORE INSERT OR UPDATE ON %I FOR EACH ROW EXECUTE FUNCTION pgl_stamp_account(%s)',
                       stampedTable.table_name, stampedTable.stamped);
    END LOOP;
END;
$$;

-- ============================================================================
-- Removing needs the remove permission
-- ============================================================================

-- ++++++++++++++++++++++++++++ pgl_guard_removal +++++++++++++++++++++++++++++
-- Deleting a row, or changing its deleted_at or removed_at (delete, restore, remove), needs the
-- remove permission. The trigger's argument names what the rows are.
CREATE FUNCTION pgl_guard_removal()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        PERFORM pgl_require_permission('remove', 'delete ' || TG_ARGV[0]);
        RETURN OLD;
    END IF;
    IF to_jsonb(NEW) -> 'deleted_at' IS DISTINCT FROM to_jsonb(OLD) -> 'deleted_at' THEN
        PERFORM pgl_require_permission('remove', CASE WHEN NEW.deleted_at IS NULL THEN 'restore ' ELSE 'delete ' END || TG_ARGV[0]);
    END IF;
    IF to_jsonb(NEW) -> 'removed_at' IS DISTINCT FROM to_jsonb(OLD) -> 'removed_at' THEN
        PERFORM pgl_require_permission('remove', 'permanently remove ' || TG_ARGV[0]);
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER a_pgl_guard_removal BEFORE UPDATE OF deleted_at, removed_at ON session
FOR EACH ROW EXECUTE FUNCTION pgl_guard_removal('sessions');

CREATE TRIGGER a_pgl_guard_removal BEFORE UPDATE OF deleted_at ON dataset
FOR EACH ROW EXECUTE FUNCTION pgl_guard_removal('datasets');

CREATE TRIGGER a_pgl_guard_removal BEFORE DELETE ON pipelines
FOR EACH ROW EXECUTE FUNCTION pgl_guard_removal('pipelines');

CREATE TRIGGER a_pgl_guard_removal BEFORE DELETE ON plans
FOR EACH ROW EXECUTE FUNCTION pgl_guard_removal('plans');

SELECT set_config('search_path', format('%I, pg_catalog', current_schema()), true);
