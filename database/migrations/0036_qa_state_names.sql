-- 0036_qa_state_names.sql
-- QA flags (notes with a QA state, 0035) renamed to the names the database viewer shows them by
-- (pglAccounts.QA_STATES and QA_LABELS): done is now firstPass (the first look, "QA first pass") and
-- passed is complete (the final sign-off, "QA complete"); issue and cleared stay. A QA first pass and an
-- issue need the qa permission, complete and cleared qaManage, as done and passed did.
--
-- Also: 0035 moved 0030's QA flags over with an empty comment as empty text rather than none, so they
-- counted as notes with text. Notes are kept as written (pgl_guard_session_history), so the guard is lifted
-- for these two corrections only, within this migration's transaction.
--
SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

ALTER TABLE session_notes DROP CONSTRAINT session_notes_qa_state_check;
ALTER TABLE session_notes DISABLE TRIGGER session_notes_immutable;
UPDATE session_notes SET qa_state = CASE qa_state WHEN 'done' THEN 'firstPass' WHEN 'passed' THEN 'complete' END
WHERE qa_state IN ('done', 'passed');
UPDATE session_notes SET body = NULL WHERE body IS NOT NULL AND btrim(body) = '';
ALTER TABLE session_notes ENABLE TRIGGER session_notes_immutable;
ALTER TABLE session_notes ADD CONSTRAINT session_notes_qa_state_check CHECK (qa_state IN ('firstPass', 'issue', 'complete', 'cleared'));

-- ++++++++++++++++++++++++++ pgl_add_session_note ++++++++++++++++++++++++++++
-- As in 0035, with the QA states renamed.
CREATE OR REPLACE FUNCTION pgl_add_session_note(checkpoint_id bigint, note_text text, new_qa_state text, shared_username text)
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
    ELSIF new_qa_state IN ('firstPass', 'issue') THEN
        PERFORM pgl_require_permission('qa', CASE WHEN new_qa_state = 'firstPass' THEN 'mark a QA first pass' ELSE 'report QA issues' END);
    ELSIF new_qa_state IN ('complete', 'cleared') THEN
        PERFORM pgl_require_permission('qaManage', CASE WHEN new_qa_state = 'complete' THEN 'mark QA complete' ELSE 'clear QA flags' END);
    ELSE
        RAISE EXCEPTION 'QA states are firstPass, issue, complete and cleared, not %', quote_nullable(new_qa_state)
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
