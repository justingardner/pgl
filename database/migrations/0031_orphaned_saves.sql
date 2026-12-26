-- 0031_orphaned_saves.sql
-- Orphaned saves, and cleaning them up (pglDatabase.cleanUpOrphanedSave; Show orphaned saves in the database viewer).
--
-- A save reserves its checkpoint's ID and folder (publication_reservations, publication_attempts: migration 0017),
-- uploads into the folder with no transaction open, and registers the checkpoint in one short transaction at the end.
-- A save that fails or is cancelled marks its attempt interrupted itself. One whose process was killed, or whose
-- computer lost power or its network, leaves its attempt reserved or transferring, its folder protected from storage
-- cleanup for 7 days. Saves report while they upload (pgl_writer_operation 'heartbeat', every 30 s), so an attempt
-- silent for much longer than that was abandoned: it is orphaned. So is an interrupted one whose files are not
-- cleaned up yet.
--
-- Cleaning one up (each step committed on its own, so stopping at any point leaves it to clean up again):
--   1. pgl_abandon_save: mark its attempt interrupted ('abandoned') if it has been silent long enough, and record who
--      cleans it up (publication_cleanups). Its save, if it somehow still runs, can then no longer register it.
--   2. Delete its uploaded files (pglDatabase.cleanUpOrphanedSave), keeping any the catalog registers.
--   3. pgl_record_save_cleanup: record that its files are gone, so it is no longer orphaned.
-- Both functions need the remove permission (Admins and Managers), as deleting checkpoints does. The reserved
-- checkpoint ID is not reused.
--
-- The migration runner supplies the transaction and search_path.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

CREATE TABLE publication_cleanups (
    attempt_id uuid PRIMARY KEY REFERENCES publication_attempts(attempt_id),
    abandoned_by bigint NOT NULL REFERENCES users(user_id),
    abandoned_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    -- once its uploaded files are deleted: when, and how many
    cleaned_at timestamptz,
    removed_files bigint CHECK (removed_files >= 0),
    removed_bytes bigint CHECK (removed_bytes >= 0)
);

REVOKE ALL PRIVILEGES ON publication_cleanups FROM PUBLIC;

-- +++++++++++++++++++++++++ pgl_guard_publication_cleanup ++++++++++++++++++++++
-- Kept as a record: only its cleanup is filled in, once.
CREATE FUNCTION pgl_guard_publication_cleanup()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'Cleanup records are kept';
    END IF;
    IF OLD.cleaned_at IS NOT NULL OR NEW.cleaned_at IS NULL
       OR (to_jsonb(NEW) - ARRAY['cleaned_at', 'removed_files', 'removed_bytes']::text[])
          IS DISTINCT FROM (to_jsonb(OLD) - ARRAY['cleaned_at', 'removed_files', 'removed_bytes']::text[]) THEN
        RAISE EXCEPTION 'A cleanup record is only completed, once';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER publication_cleanups_guard BEFORE UPDATE OR DELETE ON publication_cleanups
FOR EACH ROW EXECUTE FUNCTION pgl_guard_publication_cleanup();

-- ++++++++++++++++++++++++++++++ pgl_abandon_save ++++++++++++++++++++++++++++++
-- Step 1 of cleaning up the orphaned save of checkpoint_id (its reserved ID): stop its attempt if it has been silent for
-- at least silent_seconds (600 or more), and record who cleans it up (shared_username: for the shared login). Returns its
-- folder (object prefix). Stops if the save finished, or reported within silent_seconds (it may still be at work).
CREATE FUNCTION pgl_abandon_save(checkpoint_id bigint, silent_seconds double precision, shared_username text)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    reservationID uuid;
    reservationState text;
    attemptID uuid;
    attemptState text;
    silence double precision;
    prefix text;
    userID bigint;
BEGIN
    PERFORM pgl_require_permission('remove', 'clean up orphaned saves');
    IF silent_seconds IS NULL OR silent_seconds < 600 THEN
        RAISE EXCEPTION 'A save is orphaned only after at least 600 s without word from it, not %', quote_nullable(silent_seconds)
            USING ERRCODE = 'invalid_parameter_value';
    END IF;

    -- the reservation first, then its attempt: the order its save takes them in (pgl_writer_operation)
    SELECT reservation_id, state INTO reservationID, reservationState
    FROM publication_reservations WHERE session_id = checkpoint_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'No save reserved checkpoint %', checkpoint_id USING ERRCODE = 'no_data_found';
    END IF;
    IF reservationState <> 'reserved' THEN
        RAISE EXCEPTION 'The save of checkpoint % finished (%), so it is not orphaned', checkpoint_id, reservationState
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;

    SELECT attempt_id, state, extract(epoch FROM clock_timestamp() - COALESCE(last_heartbeat_at, created_at)), object_prefix
    INTO attemptID, attemptState, silence, prefix
    FROM publication_attempts WHERE reservation_id = reservationID FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'The save of checkpoint % has no upload', checkpoint_id USING ERRCODE = 'no_data_found';
    END IF;

    IF attemptState IN ('reserved', 'transferring') THEN
        IF silence < silent_seconds THEN
            RAISE EXCEPTION 'The save of checkpoint % reported % s ago, so it may still be at work', checkpoint_id, round(silence)::bigint
                USING ERRCODE = 'object_in_use';
        END IF;
        UPDATE publication_attempts SET state = 'interrupted', failure_code = 'abandoned' WHERE attempt_id = attemptID;
    ELSIF attemptState <> 'interrupted' THEN
        RAISE EXCEPTION 'The save of checkpoint % is %, not orphaned', checkpoint_id, attemptState
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;

    userID := pgl_account_user_id();
    IF userID IS NULL THEN
        IF shared_username IS NULL OR btrim(shared_username) = '' THEN
            RAISE EXCEPTION 'Say who cleans it up (the username in your database settings)' USING ERRCODE = 'invalid_parameter_value';
        END IF;
        INSERT INTO users (username) VALUES (btrim(shared_username)) ON CONFLICT (username) DO NOTHING;
        SELECT user_id INTO userID FROM users WHERE users.username = btrim(shared_username);
    END IF;
    INSERT INTO publication_cleanups (attempt_id, abandoned_by) VALUES (attemptID, userID) ON CONFLICT (attempt_id) DO NOTHING;
    RETURN prefix;
END;
$$;

-- +++++++++++++++++++++++++++ pgl_record_save_cleanup ++++++++++++++++++++++++++
-- Step 3: the orphaned save of checkpoint_id has had its files deleted (removed_count of them, removed_size bytes).
CREATE FUNCTION pgl_record_save_cleanup(checkpoint_id bigint, removed_count bigint, removed_size bigint)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    attemptID uuid;
BEGIN
    PERFORM pgl_require_permission('remove', 'clean up orphaned saves');
    SELECT attempt.attempt_id INTO attemptID
    FROM publication_reservations AS reservation
    JOIN publication_attempts AS attempt USING (reservation_id)
    JOIN publication_cleanups AS cleanup USING (attempt_id)
    WHERE reservation.session_id = checkpoint_id AND reservation.state = 'reserved' AND attempt.state = 'interrupted'
    FOR UPDATE OF cleanup;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'The save of checkpoint % was not stopped for cleanup (pgl_abandon_save)', checkpoint_id
            USING ERRCODE = 'object_not_in_prerequisite_state';
    END IF;
    UPDATE publication_cleanups
    SET cleaned_at = statement_timestamp(), removed_files = removed_count, removed_bytes = removed_size
    WHERE attempt_id = attemptID AND cleaned_at IS NULL;
END;
$$;

SELECT set_config('search_path', format('%I, pg_catalog', current_schema()), true);
