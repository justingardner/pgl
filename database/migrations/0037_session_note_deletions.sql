-- 0037_session_note_deletions.sql
-- Deleting notes, QA flags among them (pglAccounts.py: pglDatabase.deleteSessionNote; the database viewer's
-- notes dialog). A note is kept as written (0035); deleting one records who deleted it and when
-- (session_note_deletions, itself kept as history), and every read of notes goes through
-- session_notes_current, the notes not deleted, so a deleted note leaves lists, counts and box marks, and a
-- deleted QA flag gives the checkpoint the QA state of the flag before it. Notes are deleted only by
-- pgl_delete_session_note: its author may delete it (with the view permission), anyone else needs qaManage.
--
SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

CREATE TABLE session_note_deletions (
    note_id bigint PRIMARY KEY REFERENCES session_notes (note_id),
    deleted_by bigint NOT NULL REFERENCES users (user_id),
    deleted_at timestamptz NOT NULL DEFAULT statement_timestamp()
);

CREATE TRIGGER session_note_deletions_immutable BEFORE UPDATE OR DELETE ON session_note_deletions
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_history();

-- the notes not deleted: what every read of notes uses
CREATE VIEW session_notes_current AS
SELECT note.*
FROM session_notes AS note
WHERE NOT EXISTS (SELECT 1 FROM session_note_deletions AS deletion WHERE deletion.note_id = note.note_id);

-- each checkpoint's QA state: its latest QA flag not deleted (as in 0035, over session_notes_current)
CREATE OR REPLACE VIEW session_qa_current AS
SELECT DISTINCT ON (note.session_id)
       note.session_id, note.note_id, note.qa_state AS state, note.body AS comment, note.created_at, author.username AS created_by_username
FROM session_notes_current AS note
JOIN users AS author ON author.user_id = note.created_by
WHERE note.qa_state IS NOT NULL
ORDER BY note.session_id, note.note_id DESC;

-- +++++++++++++++++++++++++ pgl_delete_session_note +++++++++++++++++++++++++++
-- Delete note_id: its author may (with the view permission), anyone else needs qaManage. shared_username is
-- who deletes it when logged in with the shared login.
CREATE FUNCTION pgl_delete_session_note(deleted_note_id bigint, shared_username text)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    author bigint;
    userID bigint;
BEGIN
    -- (a second deletion of the same note, at the same moment, is refused by session_note_deletions' key)
    SELECT note.created_by INTO author FROM session_notes AS note WHERE note.note_id = deleted_note_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'There is no note %', deleted_note_id USING ERRCODE = 'no_data_found';
    END IF;
    IF EXISTS (SELECT 1 FROM session_note_deletions WHERE note_id = deleted_note_id) THEN
        RAISE EXCEPTION 'Note % was already deleted', deleted_note_id USING ERRCODE = 'invalid_parameter_value';
    END IF;
    userID := pgl_acting_user(shared_username, 'deleted the note');
    IF userID = author THEN
        PERFORM pgl_require_permission('view', 'delete their own note');
    ELSE
        PERFORM pgl_require_permission('qaManage', 'delete someone else''s note');
    END IF;
    INSERT INTO session_note_deletions (note_id, deleted_by) VALUES (deleted_note_id, userID);
END;
$$;
