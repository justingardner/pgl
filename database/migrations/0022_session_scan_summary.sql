-- 0022_session_scan_summary.sql
-- A short summary of each MRI scan of a checkpoint: its acquisition label,
-- series, when it was acquired, its size, volumes and TR, the behavioral run
-- it is matched to, and its acquisition parameters. Listings such as the
-- database viewer can then describe a session's scans from one query
-- instead of loading the session, which is slow over SSH.
--
-- Rows are a cache of what the checkpoint's scan metadata says. PGL writes
-- them when it saves a checkpoint, and later for checkpoints saved before
-- this migration (e.g. the database viewer, the first time it reads one).
-- A checkpoint's scans and its scan/run matches never change, so rows are
-- write-once: they cannot be updated or deleted. A missing row only means
-- the scan has not been summarized yet; readers then load the session.
--
-- parameters holds only acquisition parameters chosen by PGL (never patient
-- information from DICOM headers).
--
-- Rows can only be added for a completed checkpoint. Existing checkpoints
-- are unchanged (they start with no rows).
--
-- The migration runner supplies the transaction and search_path.
-- Application access is SELECT/INSERT only.

CREATE TABLE session_scan_summary (
    session_id bigint NOT NULL REFERENCES session(session_id),
    -- position of the scan in the checkpoint's scans (session.mri.scans), from 0
    scan_index integer NOT NULL CHECK (scan_index >= 0),
    -- how the summary was computed; readers ignore versions they do not know
    summary_version smallint NOT NULL DEFAULT 1 CHECK (summary_version >= 1),

    -- the acquisition label (e.g. the scanner's series description), else the file name
    name text NOT NULL CHECK (btrim(name) <> ''),
    -- the scan's file name (pglMRIScan.name)
    file_name text NOT NULL,
    series_number integer,
    -- when the scanner acquired it; NULL if not recorded
    acquired_at timestamptz,

    -- image size: the three spatial dimensions, then volumes (NULL for a single volume)
    dims integer[] NOT NULL DEFAULT '{}'
        CHECK (array_position(dims, NULL) IS NULL AND cardinality(dims) <= 3),
    n_volumes integer CHECK (n_volumes IS NULL OR n_volumes > 1),
    -- "< Infinity" also rejects NaN, which PostgreSQL orders above every other value
    tr_seconds double precision
        CHECK (tr_seconds IS NULL OR (tr_seconds > 0 AND tr_seconds < 'Infinity')),

    -- the behavioral run matched to this scan (session.getScanRunMatches()); NULL if none
    run_index integer CHECK (run_index IS NULL OR run_index >= 0),

    -- geometry and acquisition parameters (see pglDatabase._scanSummary)
    parameters jsonb NOT NULL DEFAULT '{}'
        CHECK (jsonb_typeof(parameters) = 'object'),

    recorded_at timestamptz NOT NULL DEFAULT statement_timestamp(),

    PRIMARY KEY (session_id, scan_index)
);

-- Write-once, and only for completed checkpoints.
CREATE FUNCTION pgl_guard_session_scan_summary()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
DECLARE
    checkpoint_status text;
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION
            'Scan summaries are write-once; they cannot be changed or deleted';
    END IF;

    SELECT status INTO checkpoint_status
    FROM session
    WHERE session_id = NEW.session_id;

    IF checkpoint_status IS DISTINCT FROM 'complete' THEN
        RAISE EXCEPTION
            'Scan summaries can only be recorded for a completed checkpoint (checkpoint % is %)',
            NEW.session_id, coalesce(checkpoint_status, 'missing');
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER session_scan_summary_guard
BEFORE INSERT OR UPDATE OR DELETE ON session_scan_summary
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_scan_summary();

REVOKE ALL PRIVILEGES ON TABLE session_scan_summary FROM PUBLIC;

COMMENT ON TABLE session_scan_summary IS
    'Write-once summary of each MRI scan of a completed checkpoint (label, series, acquisition time, size, TR, matched run, '
    'acquisition parameters), cached from its scan metadata so listings need not load the session. A missing row means not summarized yet.';

COMMENT ON COLUMN session_scan_summary.parameters IS
    'Geometry and acquisition parameters chosen by PGL (pglDatabase._scanSummary), never patient information.';
