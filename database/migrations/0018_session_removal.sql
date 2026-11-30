-- Who deleted a checkpoint, and permanent removal of deleted checkpoints
-- by storage cleanup.
--
-- deleteSession() records deleted_by; undeleteSession() clears it.
-- Checkpoints deleted before this migration keep deleted_by NULL (unknown).
--
-- pglDatabase.cleanStorage(removeDeleted=True) deletes the payload copies of
-- deleted checkpoints that nothing still needs, deletes their location rows,
-- and marks the checkpoint removed. The session row, its file links, and its
-- lineage remain as a lightweight record of what existed, when it was
-- removed, and by whom; its manifest.json, history.json, and experiment
-- settings files are kept. A removed checkpoint cannot be undeleted, loaded,
-- or modified.

ALTER TABLE session
    ADD COLUMN deleted_by bigint REFERENCES users(user_id),
    ADD COLUMN removed_at timestamptz,
    ADD COLUMN removed_by bigint REFERENCES users(user_id);

ALTER TABLE session
    ADD CONSTRAINT session_deleter_requires_deletion
    CHECK (deleted_at IS NOT NULL OR deleted_by IS NULL);

ALTER TABLE session
    ADD CONSTRAINT session_removal_recorded
    CHECK ((removed_at IS NULL) = (removed_by IS NULL));

ALTER TABLE session
    ADD CONSTRAINT session_removed_is_deleted
    CHECK (removed_at IS NULL OR deleted_at IS NOT NULL);

CREATE INDEX session_removed_index ON session (removed_at) WHERE removed_at IS NOT NULL;

-- Same rules as 0010, except that delete/undelete may also set/clear
-- deleted_by, plus a single permitted removal transition: deleted -> removed,
-- changing only removed_at/removed_by. Removed rows are frozen, which also
-- refuses undeletion.
CREATE OR REPLACE FUNCTION pgl_guard_checkpoint()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'in_progress' THEN
            RAISE EXCEPTION 'A new checkpoint must start in_progress';
        END IF;

        IF NEW.deleted_at IS NOT NULL OR NEW.deleted_by IS NOT NULL THEN
            RAISE EXCEPTION 'A new checkpoint cannot start deleted';
        END IF;

        IF NEW.removed_at IS NOT NULL OR NEW.removed_by IS NOT NULL THEN
            RAISE EXCEPTION 'A new checkpoint cannot start removed';
        END IF;

        RETURN NEW;
    END IF;

    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION
            'Checkpoint rows are never deleted; storage cleanup marks them removed';
    END IF;

    IF NEW.session_id IS DISTINCT FROM OLD.session_id THEN
        RAISE EXCEPTION 'Checkpoint IDs cannot be changed';
    END IF;

    IF OLD.removed_at IS NOT NULL THEN
        RAISE EXCEPTION
            'Checkpoint % was permanently removed and cannot be changed',
            OLD.session_id;
    END IF;

    IF NEW.removed_at IS DISTINCT FROM OLD.removed_at
       OR NEW.removed_by IS DISTINCT FROM OLD.removed_by THEN
        IF OLD.deleted_at IS NULL THEN
            RAISE EXCEPTION
                'Only deleted checkpoints can be removed (checkpoint %)',
                OLD.session_id;
        END IF;

        IF (to_jsonb(NEW) - ARRAY['removed_at', 'removed_by']::text[])
            IS DISTINCT FROM
           (to_jsonb(OLD) - ARRAY['removed_at', 'removed_by']::text[]) THEN
            RAISE EXCEPTION
                'Removal cannot also modify checkpoint metadata';
        END IF;

        RETURN NEW;
    END IF;

    IF NEW.deleted_at IS DISTINCT FROM OLD.deleted_at THEN
        IF (to_jsonb(NEW) - ARRAY['deleted_at', 'deleted_by']::text[])
            IS DISTINCT FROM
           (to_jsonb(OLD) - ARRAY['deleted_at', 'deleted_by']::text[]) THEN
            RAISE EXCEPTION
                'Delete/undelete cannot also modify checkpoint metadata';
        END IF;

        RETURN NEW;
    END IF;

    IF OLD.deleted_at IS NOT NULL THEN
        RAISE EXCEPTION
            'Deleted checkpoint % must be undeleted before modification',
            OLD.session_id;
    END IF;

    IF OLD.status = 'complete' THEN
        -- Compare every column except the two editable annotations.
        -- Newly added scientific/publication columns remain protected.
        IF (to_jsonb(NEW) - ARRAY['description', 'checkpoint_name']::text[])
            IS DISTINCT FROM
           (to_jsonb(OLD) - ARRAY['description', 'checkpoint_name']::text[]) THEN
            RAISE EXCEPTION
                'Completed checkpoint % is immutable except for checkpoint_name and description',
                OLD.session_id;
        END IF;

        RETURN NEW;
    END IF;

    IF NEW.status = 'complete' AND NOT EXISTS (
        SELECT 1
        FROM session_files
        WHERE session_id = NEW.session_id
    ) THEN
        RAISE EXCEPTION 'Cannot complete a checkpoint without files';
    END IF;

    RETURN NEW;
END;
$$;

COMMENT ON COLUMN session.deleted_by IS
    'User who soft-deleted this checkpoint; NULL while active or when deleted before this was recorded.';

COMMENT ON COLUMN session.removed_at IS
    'When storage cleanup permanently removed this deleted checkpoint''s payloads; NULL while restorable.';

COMMENT ON COLUMN session.removed_by IS
    'User who ran the storage cleanup that removed this checkpoint.';
