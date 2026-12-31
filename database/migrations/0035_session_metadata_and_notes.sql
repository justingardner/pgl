-- 0035_session_metadata_and_notes.sql
-- Edits of a session's metadata, and notes on checkpoints, with QA flags as notes (pglAccounts.py:
-- pglDatabase.setSessionMetadata, getSessionMetadata, addSessionNote, getSessionNotes; the database viewer).
--
-- Metadata edits. A checkpoint's experiment and subject are recorded in its saved files (each run's
-- experimentSettings.json, mirrored in meta.pgl_session_labels), which never change. An edit is kept here
-- instead, as history (nothing is changed or deleted), and applied wherever labels are read
-- (pgl_corrected_labels, pgl_corrected_meta), so a load and the catalog both see it.
--   experimentName, subjectID  belong to the session: kept on its original raw checkpoint (following raw
--                              replacements back to the first: pgl_lineage_root), so every checkpoint derived
--                              from it shares them. old_value and new_value are objects keyed by run index
--                              ("0", "1", ...; "session" for a session without behavioral runs), each the value
--                              (text, or null for none) of the runs it changes. The latest edit naming a run
--                              gives its value.
--   checkpointName             belongs to one checkpoint (session_id): session.checkpoint_name is changed, and
--                              old_value and new_value are its names before and after (text, or null).
-- reverted marks an edit that puts the original back (it is a new edit, so the history keeps what happened).
-- Edits are made only by pgl_edit_session_metadata, which needs the edit permission and checks that the
-- values it changes are still those the editor saw.
--
-- Notes. A note belongs to one checkpoint. A QA flag is a note with a QA state (qa_state), so a checkpoint's
-- QA state is its latest note with one (session_qa_current), set on that checkpoint only. The QA flags of
-- 0030 (session_qa, kept on the session's raw checkpoint) become notes on the checkpoints they were set on,
-- and session_qa goes. Notes are added only by pgl_add_session_note: a plain note needs the view permission,
-- QA done and issue the qa permission, passed and cleared qaManage; an issue needs its text.
--
-- Both record the logged-in account as who did it, or for the shared login the username the client gives.
--
-- The migration runner supplies the transaction and search_path.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

-- ++++++++++++++++++++++++++++ pgl_lineage_root ++++++++++++++++++++++++++++++
-- The original raw checkpoint of the session checkpoint belongs to (0030's pgl_qa_root, which goes below).
CREATE FUNCTION pgl_lineage_root(checkpoint_id bigint)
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

-- ============================================================================
-- Metadata edits
-- ============================================================================
CREATE TABLE session_metadata_edits (
    edit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- the session's original raw checkpoint
    root_session_id bigint NOT NULL REFERENCES session(session_id),
    -- the checkpoint edited from (for checkpointName, the checkpoint renamed)
    session_id bigint NOT NULL REFERENCES session(session_id),
    field text NOT NULL CHECK (field IN ('experimentName', 'subjectID', 'checkpointName')),
    old_value jsonb,
    new_value jsonb,
    reverted boolean NOT NULL DEFAULT false,
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),

    CONSTRAINT session_metadata_edits_labels CHECK (field = 'checkpointName' OR (jsonb_typeof(old_value) = 'object' AND jsonb_typeof(new_value) = 'object')),
    CONSTRAINT session_metadata_edits_name CHECK (field <> 'checkpointName' OR (jsonb_typeof(COALESCE(old_value, 'null')) IN ('string', 'null') AND jsonb_typeof(COALESCE(new_value, 'null')) IN ('string', 'null')))
);

CREATE INDEX session_metadata_edits_root ON session_metadata_edits (root_session_id, field, edit_id DESC);
CREATE INDEX session_metadata_edits_checkpoint ON session_metadata_edits (session_id, edit_id);

-- +++++++++++++++++++++++ pgl_guard_session_history ++++++++++++++++++++++++++
CREATE FUNCTION pgl_guard_session_history()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
BEGIN
    RAISE EXCEPTION '% is kept as history: add a new row instead of changing one', TG_TABLE_NAME;
END;
$$;

CREATE TRIGGER session_metadata_edits_immutable BEFORE UPDATE OR DELETE ON session_metadata_edits
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_history();

-- ++++++++++++++++++++++++++ pgl_corrected_labels ++++++++++++++++++++++++++++
-- A checkpoint's labels (an array as meta.pgl_session_labels.labels holds them: runIndex, experimentName,
-- subjectID) with its session's experimentName and subjectID edits applied: each run's value is that of the
-- latest edit naming it, else its own.
CREATE FUNCTION pgl_corrected_labels(checkpoint_id bigint, labels jsonb)
RETURNS jsonb
LANGUAGE plpgsql
STABLE
SET search_path FROM CURRENT
AS $$
DECLARE
    lineage bigint;
    corrected jsonb := '[]'::jsonb;
    label jsonb;
    runKey text;
    labelField text;
    edited jsonb;
BEGIN
    IF labels IS NULL OR jsonb_typeof(labels) <> 'array' THEN
        RETURN labels;
    END IF;
    -- most sessions have no edits: no lineage to work out
    IF NOT EXISTS (SELECT 1 FROM session_metadata_edits AS edit WHERE edit.field <> 'checkpointName') THEN
        RETURN labels;
    END IF;
    lineage := pgl_lineage_root(checkpoint_id);
    IF lineage IS NULL OR NOT EXISTS (SELECT 1 FROM session_metadata_edits AS edit WHERE edit.root_session_id = lineage AND edit.field <> 'checkpointName') THEN
        RETURN labels;
    END IF;
    FOR label IN SELECT element.value FROM jsonb_array_elements(labels) AS element(value) LOOP
        runKey := COALESCE(label ->> 'runIndex', 'session');
        FOREACH labelField IN ARRAY ARRAY['experimentName', 'subjectID'] LOOP
            SELECT edit.new_value -> runKey INTO edited
            FROM session_metadata_edits AS edit
            WHERE edit.root_session_id = lineage AND edit.field = labelField AND edit.new_value ? runKey
            ORDER BY edit.edit_id DESC
            LIMIT 1;
            IF FOUND THEN
                label := jsonb_set(label, ARRAY[labelField], edited, true);
            END IF;
        END LOOP;
        corrected := corrected || jsonb_build_array(label);
    END LOOP;
    RETURN corrected;
END;
$$;

-- ++++++++++++++++++++++++++ pgl_corrected_meta ++++++++++++++++++++++++++++++
-- A checkpoint's meta with its labels corrected (pgl_corrected_labels); the rest as it is.
CREATE FUNCTION pgl_corrected_meta(checkpoint_id bigint, meta jsonb)
RETURNS jsonb
LANGUAGE sql
STABLE
SET search_path FROM CURRENT
AS $$
    SELECT CASE WHEN jsonb_typeof(meta -> 'pgl_session_labels' -> 'labels') = 'array'
                THEN jsonb_set(meta, '{pgl_session_labels,labels}', pgl_corrected_labels(checkpoint_id, meta -> 'pgl_session_labels' -> 'labels'))
                ELSE meta END
$$;

-- +++++++++++++++++++++++++++ pgl_session_labels +++++++++++++++++++++++++++++
-- The labels the catalog shows for a checkpoint: its own (meta.pgl_session_labels.labels), else its raw
-- checkpoint's; corrected (pgl_corrected_labels), or as recorded.
CREATE FUNCTION pgl_session_labels(checkpoint_id bigint, corrected boolean)
RETURNS jsonb
LANGUAGE sql
STABLE
SET search_path FROM CURRENT
AS $$
    SELECT CASE WHEN corrected THEN pgl_corrected_labels(checkpoint.session_id, recorded.labels) ELSE recorded.labels END
    FROM session AS checkpoint
    JOIN session AS root ON root.session_id = checkpoint.root_session_id
    CROSS JOIN LATERAL (
        SELECT CASE WHEN jsonb_typeof(checkpoint.meta -> 'pgl_session_labels' -> 'labels') = 'array' AND jsonb_array_length(checkpoint.meta -> 'pgl_session_labels' -> 'labels') > 0
                    THEN checkpoint.meta -> 'pgl_session_labels' -> 'labels'
                    WHEN jsonb_typeof(root.meta -> 'pgl_session_labels' -> 'labels') = 'array'
                    THEN root.meta -> 'pgl_session_labels' -> 'labels'
                    ELSE '[]'::jsonb END AS labels
    ) AS recorded
    WHERE checkpoint.session_id = checkpoint_id
$$;

-- +++++++++++++++++++++++++++ pgl_acting_user ++++++++++++++++++++++++++++++++
-- Who does something: the logged-in account, or for the shared login the username it gives (added to users).
-- Called by the functions below, as their owner.
CREATE FUNCTION pgl_acting_user(shared_username text, what text)
RETURNS bigint
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
DECLARE
    userID bigint := pgl_account_user_id();
BEGIN
    IF userID IS NULL THEN
        IF shared_username IS NULL OR btrim(shared_username) = '' THEN
            RAISE EXCEPTION 'Say who % (the username in your database settings)', what USING ERRCODE = 'invalid_parameter_value';
        END IF;
        INSERT INTO users (username) VALUES (btrim(shared_username)) ON CONFLICT (username) DO NOTHING;
        SELECT user_id INTO userID FROM users WHERE users.username = btrim(shared_username);
    END IF;
    RETURN userID;
END;
$$;

-- +++++++++++++++++++++++ pgl_edit_session_metadata ++++++++++++++++++++++++++
-- Edit the metadata of checkpoint_id's session. changes: an array of {field, oldValue, newValue, reverted},
-- each as session_metadata_edits keeps it (oldValue: the values the editor saw, which must still be the
-- checkpoint's). shared_username is who edits when logged in with the shared login. Returns the edits' IDs.
CREATE FUNCTION pgl_edit_session_metadata(checkpoint_id bigint, changes jsonb, shared_username text)
RETURNS bigint[]
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    checkpoint record;
    lineage bigint;
    userID bigint;
    change jsonb;
    changeField text;
    labels jsonb;
    currentLabel jsonb;
    runKey text;
    editID bigint;
    editIDs bigint[] := ARRAY[]::bigint[];
BEGIN
    PERFORM pgl_require_permission('edit', 'edit a session''s metadata');
    IF changes IS NULL OR jsonb_typeof(changes) <> 'array' OR jsonb_array_length(changes) = 0 THEN
        RAISE EXCEPTION 'changes is an array of the edits to make' USING ERRCODE = 'invalid_parameter_value';
    END IF;

    SELECT session_id, root_session_id, status, deleted_at, checkpoint_name, meta INTO checkpoint FROM session WHERE session_id = checkpoint_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no checkpoint %', checkpoint_id USING ERRCODE = 'no_data_found';
    END IF;
    IF checkpoint.status <> 'complete' THEN
        RAISE EXCEPTION 'Checkpoint % is not complete, so its metadata cannot be edited', checkpoint_id USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF checkpoint.deleted_at IS NOT NULL THEN
        RAISE EXCEPTION 'Checkpoint % is deleted: undelete it before editing its metadata', checkpoint_id USING ERRCODE = 'invalid_parameter_value';
    END IF;
    lineage := pgl_lineage_root(checkpoint_id);
    userID := pgl_acting_user(shared_username, 'edited the metadata');

    -- the labels the catalog shows for it
    labels := pgl_session_labels(checkpoint_id, true);

    FOR change IN SELECT element.value FROM jsonb_array_elements(changes) AS element(value) LOOP
        changeField := change ->> 'field';
        IF changeField = 'checkpointName' THEN
            IF jsonb_typeof(COALESCE(change -> 'newValue', 'null')) NOT IN ('string', 'null') THEN
                RAISE EXCEPTION 'A checkpoint name is text' USING ERRCODE = 'invalid_parameter_value';
            END IF;
            IF checkpoint.checkpoint_name IS DISTINCT FROM (change ->> 'oldValue') THEN
                RAISE EXCEPTION 'Checkpoint %''s name changed since it was read (it is now %): look again and edit it then', checkpoint_id, quote_nullable(checkpoint.checkpoint_name)
                    USING ERRCODE = 'serialization_failure';
            END IF;
            UPDATE session SET checkpoint_name = NULLIF(btrim(change ->> 'newValue'), '') WHERE session_id = checkpoint_id;
            checkpoint.checkpoint_name := NULLIF(btrim(change ->> 'newValue'), '');
            INSERT INTO session_metadata_edits (root_session_id, session_id, field, old_value, new_value, reverted, created_by)
            VALUES (lineage, checkpoint_id, changeField, to_jsonb(change ->> 'oldValue'), to_jsonb(checkpoint.checkpoint_name), COALESCE((change ->> 'reverted')::boolean, false), userID)
            RETURNING edit_id INTO editID;
        ELSIF changeField IN ('experimentName', 'subjectID') THEN
            IF jsonb_typeof(change -> 'oldValue') <> 'object' OR jsonb_typeof(change -> 'newValue') <> 'object'
               OR (SELECT array_agg(keys.key ORDER BY keys.key) FROM jsonb_object_keys(change -> 'oldValue') AS keys(key)) IS DISTINCT FROM (SELECT array_agg(keys.key ORDER BY keys.key) FROM jsonb_object_keys(change -> 'newValue') AS keys(key))
               OR NOT EXISTS (SELECT 1 FROM jsonb_object_keys(change -> 'newValue')) THEN
                RAISE EXCEPTION 'An % edit gives the old and new value of the same runs', changeField USING ERRCODE = 'invalid_parameter_value';
            END IF;
            IF EXISTS (SELECT 1 FROM jsonb_each(change -> 'newValue') AS item WHERE jsonb_typeof(item.value) NOT IN ('string', 'null')) THEN
                RAISE EXCEPTION 'Each run''s % is text, or null for none', changeField USING ERRCODE = 'invalid_parameter_value';
            END IF;
            FOR runKey IN SELECT keys.key FROM jsonb_object_keys(change -> 'oldValue') AS keys(key) LOOP
                SELECT element.value INTO currentLabel FROM jsonb_array_elements(COALESCE(labels, '[]'::jsonb)) AS element(value) WHERE COALESCE(element.value ->> 'runIndex', 'session') = runKey LIMIT 1;
                IF NOT FOUND THEN
                    RAISE EXCEPTION 'Checkpoint % has no run %', checkpoint_id, runKey USING ERRCODE = 'invalid_parameter_value';
                END IF;
                IF COALESCE(currentLabel -> changeField, 'null'::jsonb) IS DISTINCT FROM COALESCE(change -> 'oldValue' -> runKey, 'null'::jsonb) THEN
                    RAISE EXCEPTION 'The % of checkpoint %''s session changed since it was read: look again and edit it then', changeField, checkpoint_id
                        USING ERRCODE = 'serialization_failure';
                END IF;
            END LOOP;
            INSERT INTO session_metadata_edits (root_session_id, session_id, field, old_value, new_value, reverted, created_by)
            VALUES (lineage, checkpoint_id, changeField, change -> 'oldValue', change -> 'newValue', COALESCE((change ->> 'reverted')::boolean, false), userID)
            RETURNING edit_id INTO editID;
            -- later changes in this call see this one
            labels := pgl_corrected_labels(checkpoint_id, labels);
        ELSE
            RAISE EXCEPTION 'Metadata edits are of experimentName, subjectID or checkpointName, not %', quote_nullable(changeField)
                USING ERRCODE = 'invalid_parameter_value';
        END IF;
        editIDs := editIDs || editID;
    END LOOP;
    RETURN editIDs;
END;
$$;

-- ============================================================================
-- Notes, and QA flags as notes
-- ============================================================================
CREATE TABLE session_notes (
    note_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    -- the checkpoint it is on
    session_id bigint NOT NULL REFERENCES session(session_id),
    body text,
    -- a QA flag's state, else null
    qa_state text CHECK (qa_state IN ('done', 'issue', 'passed', 'cleared')),
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),

    CONSTRAINT session_notes_text CHECK (qa_state IS NOT NULL OR btrim(COALESCE(body, '')) <> ''),
    CONSTRAINT session_notes_issue_text CHECK (qa_state IS DISTINCT FROM 'issue' OR btrim(COALESCE(body, '')) <> '')
);

CREATE INDEX session_notes_checkpoint ON session_notes (session_id, note_id);

CREATE TRIGGER session_notes_immutable BEFORE UPDATE OR DELETE ON session_notes
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_history();

-- 0030's QA flags, each on the checkpoint it was set on, in the order they were set
INSERT INTO session_notes (session_id, body, qa_state, created_by, created_at)
SELECT flag.session_id, flag.comment, flag.state, flag.created_by, flag.created_at
FROM session_qa AS flag
ORDER BY flag.qa_id;

DROP VIEW session_qa_current;
DROP FUNCTION pgl_set_qa(bigint, text, text, text);
DROP TABLE session_qa;
DROP FUNCTION pgl_guard_session_qa();
DROP FUNCTION pgl_qa_root(bigint);

-- ++++++++++++++++++++++++++ pgl_add_session_note ++++++++++++++++++++++++++++
-- Add a note to checkpoint_id, a QA flag when new_qa_state is given. shared_username is who wrote it when
-- logged in with the shared login. Returns the note's ID.
CREATE FUNCTION pgl_add_session_note(checkpoint_id bigint, note_text text, new_qa_state text, shared_username text)
RETURNS bigint
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    userID bigint;
    noteID bigint;
BEGIN
    IF new_qa_state IS NULL THEN
        PERFORM pgl_require_permission('view', 'add a note');
        IF btrim(COALESCE(note_text, '')) = '' THEN
            RAISE EXCEPTION 'A note needs its text' USING ERRCODE = 'invalid_parameter_value';
        END IF;
    ELSIF new_qa_state IN ('done', 'issue') THEN
        PERFORM pgl_require_permission('qa', 'mark QA ' || CASE WHEN new_qa_state = 'done' THEN 'done' ELSE 'issues' END);
    ELSIF new_qa_state IN ('passed', 'cleared') THEN
        PERFORM pgl_require_permission('qaManage', CASE WHEN new_qa_state = 'passed' THEN 'pass QA' ELSE 'clear QA flags' END);
    ELSE
        RAISE EXCEPTION 'QA states are done, issue, passed and cleared, not %', quote_nullable(new_qa_state)
            USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF new_qa_state = 'issue' AND btrim(COALESCE(note_text, '')) = '' THEN
        RAISE EXCEPTION 'An issue needs a note saying what it is' USING ERRCODE = 'invalid_parameter_value';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM session WHERE session_id = checkpoint_id AND removed_at IS NULL) THEN
        RAISE EXCEPTION 'There is no checkpoint %', checkpoint_id USING ERRCODE = 'no_data_found';
    END IF;

    userID := pgl_acting_user(shared_username, CASE WHEN new_qa_state IS NULL THEN 'wrote the note' ELSE 'set the QA flag' END);
    INSERT INTO session_notes (session_id, body, qa_state, created_by)
    VALUES (checkpoint_id, NULLIF(btrim(note_text), ''), new_qa_state, userID)
    RETURNING note_id INTO noteID;
    RETURN noteID;
END;
$$;

-- each checkpoint's QA state: its latest note with one
CREATE VIEW session_qa_current AS
SELECT DISTINCT ON (note.session_id)
       note.session_id, note.note_id, note.qa_state AS state, note.body AS comment, note.created_at, author.username AS created_by_username
FROM session_notes AS note JOIN users AS author ON author.user_id = note.created_by
WHERE note.qa_state IS NOT NULL
ORDER BY note.session_id, note.note_id DESC;
