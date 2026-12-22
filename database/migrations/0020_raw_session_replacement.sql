-- 0020_raw_session_replacement.sql
-- A raw checkpoint may replace an earlier raw checkpoint of the same session
-- (pglDatabase.updateRawSession), e.g. after more runs or MRI scans were
-- acquired. The new checkpoint holds every acquisition file of the one it
-- replaces plus the additions; files are shared by content, so the earlier
-- version costs only its catalog rows. Both remain: listings show the latest
-- version, and checkpoints derived from an earlier version keep using it.
--
-- Rules enforced here:
--   * only a raw checkpoint can replace, and only a raw checkpoint can be
--     replaced; the link is set when the checkpoint is created and never
--     changes;
--   * the replaced checkpoint must be complete and not deleted when the
--     replacement is created;
--   * at most one live (not deleted, not failed) checkpoint replaces a given
--     checkpoint, so versions form a single chain, never a fork;
--   * a replacement can only complete if it still holds every acquisition
--     file of the checkpoint it replaces (top-level bookkeeping files such as
--     manifest.json and history.json, and the mri/mri.json and mne/mne.json
--     collection indexes, which list the scans, are exempt).
-- Existing checkpoints are unchanged (replaces_session_id NULL).

ALTER TABLE session
    ADD COLUMN replaces_session_id bigint REFERENCES session(session_id);

ALTER TABLE session
    ADD CONSTRAINT session_replacement_raw_only
    CHECK (
        replaces_session_id IS NULL
        OR (origin = 'raw' AND replaces_session_id <> session_id)
    );

-- One live replacement per checkpoint: a failed or deleted attempt does not
-- block another, but two live versions can never replace the same one.
CREATE UNIQUE INDEX session_one_live_replacement
ON session (replaces_session_id)
WHERE replaces_session_id IS NOT NULL
  AND deleted_at IS NULL
  AND status <> 'failed';

-- SECURITY DEFINER: the restricted publication writer may lack SELECT on
-- session, but must still be able to create a replacement.
CREATE FUNCTION pgl_guard_checkpoint_replacement()
RETURNS trigger
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path FROM CURRENT
AS $$
DECLARE
    target_origin text;
    target_status text;
    target_deleted_at timestamptz;
    missing_name text;
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF NEW.replaces_session_id IS DISTINCT FROM OLD.replaces_session_id THEN
            RAISE EXCEPTION
                'The checkpoint that checkpoint % replaces cannot be changed',
                OLD.session_id;
        END IF;

        -- On completion, the replacement must hold every acquisition file
        -- of the checkpoint it replaces (compared by content, so files may
        -- move, e.g. when an added run is earlier and run numbers shift).
        IF NEW.replaces_session_id IS NOT NULL
           AND NEW.status = 'complete'
           AND OLD.status IS DISTINCT FROM 'complete' THEN
            SELECT old_link.name
            INTO missing_name
            FROM (
                SELECT content.sha256, min(link.name) AS name, count(*) AS copies
                FROM session_files AS link
                JOIN files AS content ON content.file_id = link.file_id
                WHERE link.session_id = NEW.replaces_session_id
                  AND link.deleted_at IS NULL
                  AND position('/' IN link.name) > 0
                  AND link.name NOT IN ('mri/mri.json', 'mne/mne.json')
                GROUP BY content.sha256
            ) AS old_link
            LEFT JOIN (
                SELECT content.sha256, count(*) AS copies
                FROM session_files AS link
                JOIN files AS content ON content.file_id = link.file_id
                WHERE link.session_id = NEW.session_id
                  AND link.deleted_at IS NULL
                GROUP BY content.sha256
            ) AS new_link ON new_link.sha256 = old_link.sha256
            WHERE coalesce(new_link.copies, 0) < old_link.copies
            ORDER BY old_link.name
            LIMIT 1;

            IF FOUND THEN
                RAISE EXCEPTION
                    'Checkpoint % cannot replace checkpoint %: it does not contain % (a replacement must keep every acquisition file)',
                    NEW.session_id, NEW.replaces_session_id, missing_name;
            END IF;
        END IF;

        RETURN NEW;
    END IF;

    IF NEW.replaces_session_id IS NULL THEN
        RETURN NEW;
    END IF;

    -- Hold the replaced checkpoint through the caller's transaction.
    SELECT origin, status, deleted_at
    INTO target_origin, target_status, target_deleted_at
    FROM session
    WHERE session_id = NEW.replaces_session_id
    FOR SHARE;

    IF NOT FOUND THEN
        RAISE EXCEPTION
            'Checkpoint % does not exist, so it cannot be replaced', NEW.replaces_session_id;
    END IF;

    IF target_origin IS DISTINCT FROM 'raw' THEN
        RAISE EXCEPTION
            'Checkpoint % is not a raw checkpoint; only raw checkpoints can be replaced', NEW.replaces_session_id;
    END IF;

    IF target_status IS DISTINCT FROM 'complete' THEN
        RAISE EXCEPTION
            'Checkpoint % is not complete, so it cannot be replaced', NEW.replaces_session_id;
    END IF;

    IF target_deleted_at IS NOT NULL THEN
        RAISE EXCEPTION
            'Checkpoint % is deleted, so it cannot be replaced', NEW.replaces_session_id;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER session_guard_replacement
BEFORE INSERT OR UPDATE ON session
FOR EACH ROW EXECUTE FUNCTION pgl_guard_checkpoint_replacement();

COMMENT ON COLUMN session.replaces_session_id IS
    'Earlier raw checkpoint of the same session that this raw checkpoint replaces (it holds all of its acquisition files plus additions); NULL for a first version and for derived checkpoints.';
