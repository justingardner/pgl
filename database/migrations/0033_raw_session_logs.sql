-- 0033_raw_session_logs.sql
-- Raw checkpoints keep the logs of the actions that loaded them (pglDatabase.saveRawSession): the console
-- transcripts, command logs and the record of the commands run, stored as derived attachments are
-- (derived/fNNNNNN/<filename>, registered with role 'derived'), in a new raw contract, pgl.raw.session.v3
-- (raw v2 with the logs; MRI or MNE, optionally with behavior). A raw save with no logs to keep is v2 (MRI)
-- or v1 (MNE), as before.
--
-- Two functions change, nothing else:
--   * pgl_supersede_writer (0017) returns an existing raw checkpoint holding exactly the same contents as a
--     save; it accepted only pgl.raw.session.v2, so a repeated MNE (v1) or v3 save failed. It now accepts
--     the raw session contracts v1, v2 and v3. The rest of its definition is unchanged.
--   * pgl_guard_checkpoint_replacement (0020) requires a new version of a raw checkpoint
--     (updateRawSession) to hold every acquisition file of the one it replaces; the logs are not
--     acquisition files, so a new version (e.g. loaded afresh with the added runs) need not keep the logs
--     of the version it replaces. The rest of its definition is unchanged.
-- CREATE OR REPLACE keeps each function's owner and privileges.
--
-- The migration runner supplies the transaction and search_path.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

-- ++++++++++++++++++++++++++++ pgl_supersede_writer ++++++++++++++++++++++++++++
-- As in 0017 (schema-qualified there, so substituted here the same way), accepting raw v1, v2 and v3.
DO $pgl_install_raw_logs$
DECLARE
    target_schema text := current_schema();
    definition text := $pgl_raw_logs_definition$
CREATE OR REPLACE FUNCTION __SCHEMA__.pgl_supersede_writer(
    requested_attempt uuid,
    supplied_secret text,
    requested_result bigint,
    expected_hash text
)
RETURNS bigint
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $function$
DECLARE
    stored_verifier text;
    actual_verifier text;
    reservation_uuid uuid;
    reserved_session bigint;
    reservation_state text;
    attempt_state text;
    recorded_result bigint;
    recorded_hash text;
BEGIN
    IF supplied_secret IS NULL OR supplied_secret !~ '^[0-9a-f]{64}$' THEN
        RAISE EXCEPTION USING ERRCODE = '42501',
            MESSAGE = 'Writer authorization failed';
    END IF;

    SELECT verifier INTO stored_verifier
    FROM __SCHEMA__.publication_writer_credentials
    WHERE attempt_id = requested_attempt;

    actual_verifier := encode(sha256(
        convert_to('pgl.publication.writer.v1', 'UTF8')
        || decode('00', 'hex')
        || convert_to(requested_attempt::text, 'UTF8')
        || decode('00', 'hex')
        || decode(supplied_secret, 'hex')
    ), 'hex');

    IF stored_verifier IS NULL
       OR actual_verifier IS DISTINCT FROM stored_verifier THEN
        RAISE EXCEPTION USING ERRCODE = '42501',
            MESSAGE = 'Writer authorization failed';
    END IF;

    IF requested_result IS NULL OR requested_result < 0
       OR expected_hash IS NULL OR expected_hash !~ '^[0-9a-f]{64}$' THEN
        RAISE EXCEPTION 'Invalid reuse result identity';
    END IF;

    SELECT reservation_id INTO reservation_uuid
    FROM __SCHEMA__.publication_attempts
    WHERE attempt_id = requested_attempt;

    SELECT session_id, state INTO reserved_session, reservation_state
    FROM __SCHEMA__.publication_reservations
    WHERE reservation_id = reservation_uuid FOR UPDATE;

    SELECT state INTO attempt_state
    FROM __SCHEMA__.publication_attempts
    WHERE attempt_id = requested_attempt FOR UPDATE;

    IF requested_result = reserved_session
       OR EXISTS (
           SELECT 1 FROM __SCHEMA__.session
           WHERE session_id = reserved_session
       ) THEN
        RAISE EXCEPTION 'Reserved checkpoint must remain unpublished for reuse';
    END IF;

    -- Keep the result active and stable through this transaction.
    PERFORM 1 FROM __SCHEMA__.session
    WHERE session_id = requested_result
      AND origin = 'raw'
      AND status = 'complete'
      AND deleted_at IS NULL
      AND contract_version IN ('pgl.raw.session.v1', 'pgl.raw.session.v2', 'pgl.raw.session.v3')
      AND manifest_hash = expected_hash
    FOR SHARE;

    IF NOT FOUND THEN
        RAISE EXCEPTION
            'Reuse result is missing, deleted, incomplete, or does not match';
    END IF;

    SELECT result_session_id, manifest_hash
    INTO recorded_result, recorded_hash
    FROM __SCHEMA__.publication_reuse_results
    WHERE reservation_id = reservation_uuid;

    IF FOUND THEN
        IF reservation_state IS DISTINCT FROM 'superseded'
           OR attempt_state IS DISTINCT FROM 'superseded'
           OR recorded_result IS DISTINCT FROM requested_result
           OR recorded_hash IS DISTINCT FROM expected_hash THEN
            RAISE EXCEPTION 'Recorded reuse result does not match this retry';
        END IF;
        RETURN recorded_result;
    END IF;

    IF reservation_state IS DISTINCT FROM 'reserved'
       OR attempt_state IS DISTINCT FROM 'transferring' THEN
        RAISE EXCEPTION 'Attempt is not eligible for supersession';
    END IF;

    INSERT INTO __SCHEMA__.publication_reuse_results (
        reservation_id, attempt_id, result_session_id, manifest_hash
    ) VALUES (
        reservation_uuid, requested_attempt, requested_result, expected_hash
    );

    INSERT INTO __SCHEMA__.publication_finalization_authority
        (transaction_id, reservation_id, attempt_id)
    VALUES (pg_current_xact_id(), reservation_uuid, requested_attempt);

    UPDATE __SCHEMA__.publication_attempts SET state = 'superseded'
    WHERE attempt_id = requested_attempt;

    UPDATE __SCHEMA__.publication_reservations SET state = 'superseded'
    WHERE reservation_id = reservation_uuid;

    DELETE FROM __SCHEMA__.publication_finalization_authority
    WHERE transaction_id = pg_current_xact_id()
      AND reservation_id = reservation_uuid
      AND attempt_id = requested_attempt;

    RETURN requested_result;
END;
$function$;
$pgl_raw_logs_definition$;
BEGIN
    IF target_schema IS NULL OR target_schema = 'pg_catalog' THEN
        RAISE EXCEPTION 'Application schema must be selected';
    END IF;
    definition := replace(definition, '__SCHEMA__', quote_ident(target_schema));
    EXECUTE definition;
END;
$pgl_install_raw_logs$;

-- ++++++++++++++++++++++ pgl_guard_checkpoint_replacement ++++++++++++++++++++++
-- As in 0020, with the logs (derived/...) exempt from what a replacement must keep.
CREATE OR REPLACE FUNCTION pgl_guard_checkpoint_replacement()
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
        -- Logs of actions (derived/...) are not acquisition files.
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
                  AND link.name NOT LIKE 'derived/%'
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
