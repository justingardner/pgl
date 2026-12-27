-- 0032_stanford_sign_in.sql
-- Signing in with Stanford (pglStanfordLoginService.py): a person signs in at Stanford (SUNet ID and Duo, in
-- their browser), and the database's login service, holding the sign-in's client secret, turns that into a
-- temporary PostgreSQL login for their account, as a pipeline run's login is made (run_logins, 0029).
--
-- Each database chooses (account_settings, set with pgl_set_stanford_sign_in, needing the accounts
-- permission): whether Stanford sign-in is on (off until an admin turns it on), whether a first sign-in
-- creates the account (in the default group, with the name and email Stanford gives; admins raise its
-- permissions), and optionally the Stanford workgroups a person must be in.
--
-- An account is matched by its SUNet ID (accounts.sunet_id), else by its name when that is the SUNet ID and
-- no SUNet ID is linked to it yet (account names are SUNet IDs by convention), which links it. A sign-in
-- login acts as its account, ends when it expires (12 h by default), when its account is disabled, or when
-- its holder signs out, and is removed the next time roles are synced.
--
-- pgl_stanford_sign_in is for the login service only (it runs as the database administrator on the
-- database's server): no PostgreSQL login of the database may call it.
--
-- The migration runner supplies the transaction and search_path.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

ALTER TABLE account_settings
    ADD COLUMN stanford_sign_in boolean NOT NULL DEFAULT false,
    ADD COLUMN stanford_create_accounts boolean NOT NULL DEFAULT true,
    ADD COLUMN stanford_workgroups text[] NOT NULL DEFAULT ARRAY[]::text[]
        CHECK (array_position(stanford_workgroups, NULL) IS NULL);

ALTER TABLE accounts ADD COLUMN sunet_id text UNIQUE CHECK (sunet_id IS NULL OR sunet_id ~ '^[a-z][a-z0-9]{0,29}$');

-- temporary logins made by signing in (pgl_stanford_sign_in)
CREATE TABLE sign_in_logins (
    role_name text PRIMARY KEY,
    account_name text NOT NULL REFERENCES accounts(account_name) ON DELETE CASCADE,
    method text NOT NULL CHECK (method IN ('stanford')),
    -- the computer the sign-in came from, as the person's PGL said
    from_host text,
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    expires_at timestamptz NOT NULL,
    ended_at timestamptz
);

CREATE INDEX sign_in_logins_account ON sign_in_logins (account_name);

-- ============================================================================
-- Sign-in logins act as their account
-- ============================================================================

-- ++++++++++++++++++++++++++++++ pgl_account_of ++++++++++++++++++++++++++++++
-- The account a PostgreSQL login belongs to: its own, a run login's (the account that started the run), or a sign-in login's.
CREATE OR REPLACE FUNCTION pgl_account_of(login text)
RETURNS text
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    SELECT COALESCE((SELECT account.account_name FROM accounts AS account WHERE account.role_name = login),
                    (SELECT run.account_name FROM run_logins AS run WHERE run.role_name = login),
                    (SELECT signIn.account_name FROM sign_in_logins AS signIn WHERE signIn.role_name = login))
$$;

-- +++++++++++++++++++++++++++++ pgl_my_account +++++++++++++++++++++++++++++++
-- The logged-in account: as in 0029, but run_login is true only for a pipeline run's login (not a sign-in login).
CREATE OR REPLACE FUNCTION pgl_my_account()
RETURNS TABLE (account_name text, display_name text, email text, shared boolean, run_login boolean,
               groups text[], permissions text[], must_change_password boolean)
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
    SELECT account.account_name, account.display_name, account.email, account.shared,
           EXISTS (SELECT 1 FROM run_logins AS run WHERE run.role_name = session_user::text),
           COALESCE((SELECT array_agg(grouped.name ORDER BY grouped.name)
                     FROM account_group_members AS member JOIN account_groups AS grouped USING (group_id)
                     WHERE member.account_name = account.account_name), ARRAY[]::text[]),
           ARRAY(SELECT permission FROM unnest(pgl_permissions()) AS permission WHERE pgl_has_permission(permission)),
           account.must_change_password
    FROM accounts AS account
    WHERE account.account_name = pgl_account_of(session_user::text)
$$;

-- +++++++++++++++++++++++++ pgl_sync_account_roles +++++++++++++++++++++++++++
-- As in 0029 (kept as pgl_sync_account_roles_0029), then: no sign-in logins that ended or expired, or whose account is disabled.
ALTER FUNCTION pgl_sync_account_roles() RENAME TO pgl_sync_account_roles_0029;

CREATE FUNCTION pgl_sync_account_roles()
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    stale text;
BEGIN
    PERFORM pgl_sync_account_roles_0029();
    FOR stale IN
        SELECT signIn.role_name FROM sign_in_logins AS signIn JOIN accounts AS account USING (account_name)
        WHERE signIn.ended_at IS NOT NULL OR signIn.expires_at < statement_timestamp() OR account.disabled_at IS NOT NULL
    LOOP
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = stale) THEN
                EXECUTE format('DROP ROLE %I', stale);
            END IF;
            DELETE FROM sign_in_logins WHERE role_name = stale;
        EXCEPTION WHEN dependent_objects_still_exist OR object_in_use THEN
            -- tried again next time
            NULL;
        END;
    END LOOP;
END;
$$;

-- ++++++++++++++++++++++++++ pgl_set_account_enabled +++++++++++++++++++++++++
-- As in 0029 (kept as pgl_set_account_enabled_0029); disabling an account also ends its sign-in logins and their connections.
ALTER FUNCTION pgl_set_account_enabled(text, boolean) RENAME TO pgl_set_account_enabled_0029;

CREATE FUNCTION pgl_set_account_enabled(target text, enabled boolean)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    ending text[];
BEGIN
    IF NOT enabled THEN
        SELECT COALESCE(array_agg(role_name), ARRAY[]::text[]) INTO ending FROM sign_in_logins WHERE account_name = target AND ended_at IS NULL;
        UPDATE sign_in_logins SET ended_at = statement_timestamp() WHERE account_name = target AND ended_at IS NULL;
        -- their connections end now, while their roles still exist to find them by (syncing the roles drops them)
        PERFORM pg_terminate_backend(activity.pid) FROM pg_stat_activity AS activity WHERE activity.usename = ANY (ending);
    END IF;
    PERFORM pgl_set_account_enabled_0029(target, enabled);
END;
$$;

-- ============================================================================
-- Signing in
-- ============================================================================

-- +++++++++++++++++++++++++++ pgl_stanford_sign_in +++++++++++++++++++++++++++
-- For the login service, once Stanford has said who signed in: their SUNet ID, name and email, and the workgroups Stanford
-- released. Finds (or creates, if this database does) their account and makes a login for it with verifier (a SCRAM-SHA-256
-- verifier: the password never reaches the server) for valid_seconds. Returns {login, account, created, expiresAt}.
CREATE FUNCTION pgl_stanford_sign_in(sunet text, new_display_name text, new_email text, workgroups text[], verifier text,
                                     valid_seconds integer, from_host text)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    setting account_settings%ROWTYPE;
    account accounts%ROWTYPE;
    created boolean := false;
    loginRole text;
    signInRole text;
    userID bigint;
    expires timestamptz := statement_timestamp() + make_interval(secs => valid_seconds);
BEGIN
    SELECT * INTO setting FROM account_settings;
    IF NOT setting.stanford_sign_in THEN
        RAISE EXCEPTION 'Stanford sign-in is off for this database' USING ERRCODE = 'insufficient_privilege',
            HINT = 'An admin turns it on (Accounts in the database viewer).';
    END IF;
    IF sunet IS NULL OR sunet !~ '^[a-z][a-z0-9]{0,29}$' THEN
        RAISE EXCEPTION 'Stanford gave no usable SUNet ID (%)', quote_nullable(sunet) USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF cardinality(setting.stanford_workgroups) > 0 AND NOT (COALESCE(workgroups, ARRAY[]::text[]) && setting.stanford_workgroups) THEN
        RAISE EXCEPTION '% is not in a Stanford workgroup that may use this database (%)', sunet, array_to_string(setting.stanford_workgroups, ', ')
            USING ERRCODE = 'insufficient_privilege', HINT = 'Ask an admin of the database.';
    END IF;
    IF valid_seconds IS NULL OR valid_seconds < 60 OR valid_seconds > 7 * 86400 THEN
        RAISE EXCEPTION 'A sign-in lasts between a minute and 7 days, not % seconds', valid_seconds USING ERRCODE = 'invalid_parameter_value';
    END IF;
    PERFORM pgl_check_verifier(verifier);

    -- the account: linked to this SUNet ID, else named by it (and not linked to another), which links it
    SELECT * INTO account FROM accounts WHERE sunet_id = sunet FOR UPDATE;
    IF NOT FOUND THEN
        SELECT * INTO account FROM accounts WHERE account_name = sunet AND NOT shared AND sunet_id IS NULL FOR UPDATE;
        IF FOUND THEN
            UPDATE accounts SET sunet_id = sunet WHERE account_name = account.account_name;
        ELSIF setting.stanford_create_accounts THEN
            loginRole := pgl_role_name('user', sunet);
            IF EXISTS (SELECT 1 FROM accounts WHERE account_name = sunet) OR EXISTS (SELECT 1 FROM pg_roles WHERE rolname = loginRole) THEN
                RAISE EXCEPTION 'There is already an account or login named %, not linked to this SUNet ID', sunet
                    USING HINT = 'Ask an admin of the database.';
            END IF;
            INSERT INTO users (username, display_name) VALUES (sunet, NULLIF(btrim(new_display_name), ''))
            ON CONFLICT (username) DO NOTHING;
            SELECT user_id INTO userID FROM users WHERE username = sunet;
            -- it logs in by signing in (it has no password until its holder chooses one)
            EXECUTE format('CREATE ROLE %I NOLOGIN', loginRole);
            INSERT INTO accounts (account_name, role_name, user_id, display_name, email, sunet_id)
            VALUES (sunet, loginRole, userID, NULLIF(btrim(new_display_name), ''), NULLIF(btrim(new_email), ''), sunet);
            INSERT INTO account_group_members (account_name, group_id)
            SELECT sunet, default_group_id FROM account_settings WHERE default_group_id IS NOT NULL;
            created := true;
        ELSE
            RAISE EXCEPTION 'There is no account for %', sunet USING ERRCODE = 'insufficient_privilege',
                HINT = 'Ask an admin of the database to create one named by your SUNet ID.';
        END IF;
        SELECT * INTO account FROM accounts WHERE sunet_id = sunet;
    END IF;
    IF account.disabled_at IS NOT NULL THEN
        RAISE EXCEPTION 'The account % is disabled', account.account_name USING ERRCODE = 'insufficient_privilege',
            HINT = 'Ask an admin of the database.';
    END IF;

    -- what Stanford says fills in what the account does not have yet (an admin's or the holder's own entries stay)
    UPDATE accounts SET display_name = COALESCE(display_name, NULLIF(btrim(new_display_name), '')),
                        email = COALESCE(email, CASE WHEN btrim(new_email) ~ '^[^@[:space:]]+@[^@[:space:]]+$' THEN btrim(new_email) END)
    WHERE account_name = account.account_name;

    -- removes ended and expired sign-in logins, and gives a new account its roles
    PERFORM pgl_sync_account_roles();
    LOOP
        signInRole := pgl_role_name('signin', substr(md5(random()::text || clock_timestamp()::text), 1, 12));
        EXIT WHEN NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = signInRole);
    END LOOP;
    EXECUTE format('CREATE ROLE %I LOGIN PASSWORD %L VALID UNTIL %L IN ROLE %I', signInRole, verifier, expires::text, account.role_name);
    INSERT INTO sign_in_logins (role_name, account_name, method, from_host, expires_at)
    VALUES (signInRole, account.account_name, 'stanford', NULLIF(btrim(from_host), ''), expires);
    RETURN jsonb_build_object('login', signInRole, 'account', account.account_name, 'created', created, 'expiresAt', expires);
END;
$$;

-- ++++++++++++++++++++++++++++++ pgl_end_sign_in +++++++++++++++++++++++++++++
-- Sign out: the logged-in sign-in login can no longer log in (its present connection carries on), and is removed the
-- next time roles are synced. Nothing for other logins.
CREATE FUNCTION pgl_end_sign_in()
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM sign_in_logins WHERE role_name = session_user::text AND ended_at IS NULL) THEN
        UPDATE sign_in_logins SET ended_at = statement_timestamp() WHERE role_name = session_user::text;
        EXECUTE format('ALTER ROLE %I NOLOGIN', session_user);
    END IF;
END;
$$;

-- ++++++++++++++++++++++++ pgl_set_stanford_sign_in ++++++++++++++++++++++++++
-- Turn Stanford sign-in on or off, choose whether a first sign-in creates the account, and the workgroups a person must be
-- in (none: anyone with a SUNet ID).
CREATE FUNCTION pgl_set_stanford_sign_in(enabled boolean, create_accounts boolean, workgroups text[])
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
BEGIN
    PERFORM pgl_require_permission('accounts', 'change how people sign in');
    IF enabled IS NULL OR create_accounts IS NULL THEN
        RAISE EXCEPTION 'Say whether Stanford sign-in is on, and whether it creates accounts' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    UPDATE account_settings SET stanford_sign_in = enabled, stanford_create_accounts = create_accounts,
        stanford_workgroups = ARRAY(SELECT DISTINCT btrim(name) FROM unnest(COALESCE(workgroups, ARRAY[]::text[])) AS name WHERE btrim(name) <> '' ORDER BY 1);
END;
$$;

-- what the Accounts page shows of how people sign in
CREATE VIEW sign_in_settings AS
SELECT stanford_sign_in, stanford_create_accounts, stanford_workgroups FROM account_settings;

SELECT set_config('search_path', format('%I, pg_catalog', current_schema()), true);
