-- 0028_pending_actions.sql
-- The actions waiting to run on a checkpoint (meta.pgl_pending: a pipeline run that stopped part way
-- keeps the steps it did not run, see pglActionable._pendingRecord) can be changed after it is
-- complete: the database viewer edits their settings or removes some, and Continue running runs them.
-- They are what is still to be done, not part of what the checkpoint holds, so its contents, lineage
-- and the rest of meta stay immutable. pgl_guard_checkpoint is as in 0018_session_removal.sql except
-- for the completed-checkpoint comparison.
--
-- The migration runner supplies the transaction and search_path.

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
        -- and the actions waiting to run (meta.pgl_pending), which are not part of what it holds
        IF (to_jsonb(NEW) - ARRAY['description', 'checkpoint_name', 'meta']::text[])
            IS DISTINCT FROM
           (to_jsonb(OLD) - ARRAY['description', 'checkpoint_name', 'meta']::text[])
           OR (COALESCE(NEW.meta, '{}'::jsonb) - 'pgl_pending')
            IS DISTINCT FROM
           (COALESCE(OLD.meta, '{}'::jsonb) - 'pgl_pending') THEN
            RAISE EXCEPTION
                'Completed checkpoint % is immutable except for checkpoint_name, description and the actions waiting to run (meta.pgl_pending)',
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
