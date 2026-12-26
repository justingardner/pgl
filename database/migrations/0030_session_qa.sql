-- 0030_session_qa.sql
-- Quality-assurance flags on sessions (pglAccounts.py: session.setQA, session.getQA; the database viewer).
--
-- Each flag is a state with an optional comment, kept as history: nothing is changed or deleted, and a
-- session's QA state is its latest flag.
--   done     QA was done (needs the qa permission)
--   issue    there is a problem, said in the comment (qa)
--   passed   QA passed (qaManage)
--   cleared  earlier flags no longer apply (qaManage)
-- A flag belongs to the session, not to one checkpoint: it is recorded on the session's original raw
-- checkpoint (following raw replacements back to the first version), so every checkpoint of the session
-- shares it; the checkpoint looked at is kept with it.
--
-- Flags are added only by pgl_set_qa, which checks the permission. It records the logged-in account
-- as who set it, or for the shared login the username the client gives.
--
-- The migration runner supplies the transaction and search_path.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

CREATE TABLE session_qa (
    qa_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- the session's original raw checkpoint
    root_session_id bigint NOT NULL REFERENCES session(session_id),
    -- the checkpoint looked at
    session_id bigint NOT NULL REFERENCES session(session_id),
    state text NOT NULL CHECK (state IN ('done', 'issue', 'passed', 'cleared')),
    comment text,
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),

    CONSTRAINT session_qa_issue_comment CHECK (state <> 'issue' OR btrim(COALESCE(comment, '')) <> '')
);

CREATE INDEX session_qa_root ON session_qa (root_session_id, qa_id DESC);

-- +++++++++++++++++++++++++++++ pgl_guard_session_qa +++++++++++++++++++++++++
CREATE FUNCTION pgl_guard_session_qa()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
BEGIN
    RAISE EXCEPTION 'QA flags are kept as history: add a new flag instead of changing one';
END;
$$;

CREATE TRIGGER session_qa_immutable BEFORE UPDATE OR DELETE ON session_qa
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_qa();

-- ++++++++++++++++++++++++++++++ pgl_qa_root +++++++++++++++++++++++++++++++++
-- The original raw checkpoint of the session checkpoint belongs to.
CREATE FUNCTION pgl_qa_root(checkpoint_id bigint)
RETURNS bigint
LANGUAGE sql
STABLE
SET search_path FROM CURRENT
AS $$
    WITH RECURSIVE versions(session_id, replaces_session_id, depth) AS (
        SELECT raw.session_id, raw.replaces_session_id, 0
        FROM session AS raw
        WHERE raw.session_id = (SELECT root_session_id FROM session WHERE session_id = checkpoint_id)
        UNION ALL
        SELECT earlier.session_id, earlier.replaces_session_id, versions.depth + 1
        FROM session AS earlier JOIN versions ON earlier.session_id = versions.replaces_session_id
        WHERE versions.depth < 1000
    )
    SELECT session_id FROM versions ORDER BY depth DESC LIMIT 1
$$;

-- ++++++++++++++++++++++++++++++ pgl_set_qa ++++++++++++++++++++++++++++++++++
-- Flag the session of checkpoint_id. shared_username is who set it when logged in with the shared login.
-- Returns the flag's ID.
CREATE FUNCTION pgl_set_qa(checkpoint_id bigint, new_state text, new_comment text, shared_username text)
RETURNS bigint
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    root bigint;
    userID bigint;
    flagID bigint;
BEGIN
    IF new_state IN ('done', 'issue') THEN
        PERFORM pgl_require_permission('qa', 'mark QA ' || CASE WHEN new_state = 'done' THEN 'done' ELSE 'issues' END);
    ELSIF new_state IN ('passed', 'cleared') THEN
        PERFORM pgl_require_permission('qaManage', CASE WHEN new_state = 'passed' THEN 'pass QA' ELSE 'clear QA flags' END);
    ELSE
        RAISE EXCEPTION 'QA states are done, issue, passed and cleared, not %', quote_nullable(new_state)
            USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF new_state = 'issue' AND btrim(COALESCE(new_comment, '')) = '' THEN
        RAISE EXCEPTION 'An issue needs a comment saying what it is' USING ERRCODE = 'invalid_parameter_value';
    END IF;

    root := pgl_qa_root(checkpoint_id);
    IF root IS NULL THEN
        RAISE EXCEPTION 'There is no checkpoint %', checkpoint_id USING ERRCODE = 'no_data_found';
    END IF;

    userID := pgl_account_user_id();
    IF userID IS NULL THEN
        IF shared_username IS NULL OR btrim(shared_username) = '' THEN
            RAISE EXCEPTION 'Say who set the flag (the username in your database settings)' USING ERRCODE = 'invalid_parameter_value';
        END IF;
        INSERT INTO users (username) VALUES (btrim(shared_username)) ON CONFLICT (username) DO NOTHING;
        SELECT user_id INTO userID FROM users WHERE users.username = btrim(shared_username);
    END IF;

    INSERT INTO session_qa (root_session_id, session_id, state, comment, created_by)
    VALUES (root, checkpoint_id, new_state, NULLIF(btrim(new_comment), ''), userID)
    RETURNING qa_id INTO flagID;
    RETURN flagID;
END;
$$;

-- each session's QA state: its latest flag
CREATE VIEW session_qa_current AS
SELECT DISTINCT ON (flag.root_session_id)
       flag.root_session_id, flag.qa_id, flag.session_id, flag.state, flag.comment, flag.created_at, author.username AS created_by_username
FROM session_qa AS flag JOIN users AS author ON author.user_id = flag.created_by
ORDER BY flag.root_session_id, flag.qa_id DESC;

SELECT set_config('search_path', format('%I, pg_catalog', current_schema()), true);
