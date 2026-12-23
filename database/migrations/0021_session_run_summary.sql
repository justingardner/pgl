-- 0021_session_run_summary.sql
-- A short summary of each behavioral run of a checkpoint: its main task and
-- number of trials, every task's name, when it started and how long it ran.
-- Listings such as the database viewer can then describe a session's runs
-- from one query instead of opening every run's files, which is slow over
-- SSH (each file costs several network round trips).
--
-- Rows are a cache of what the checkpoint's run files say. PGL writes them
-- when it saves a checkpoint, and later for checkpoints saved before this
-- migration (e.g. the database viewer, the first time it reads one). A
-- checkpoint's runs never change, so rows are write-once: they cannot be
-- updated or deleted. A missing row only means the run has not been
-- summarized yet; readers then fall back to the run files.
--
-- Rows can only be added for a completed checkpoint. Existing checkpoints
-- are unchanged (they start with no rows).
--
-- The migration runner supplies the transaction and search_path.
-- Application access is SELECT/INSERT only.

CREATE TABLE session_run_summary (
    session_id bigint NOT NULL REFERENCES session(session_id),
    -- position of the run in the checkpoint's runs (session.runs), from 0
    run_index integer NOT NULL CHECK (run_index >= 0),
    -- how the summary was computed; readers ignore versions they do not know
    summary_version smallint NOT NULL DEFAULT 1 CHECK (summary_version >= 1),

    -- the task with the most trials, preferring tasks set to run a fixed
    -- number of trials (pglRun.getTask()); NULL if the run has no tasks
    main_task text,
    n_trials integer CHECK (n_trials IS NULL OR n_trials >= 0),
    -- every task of the run, in order
    task_names text[] NOT NULL DEFAULT '{}'
        CHECK (array_position(task_names, NULL) IS NULL),

    -- the run's recorded start (run.data.startDateTime) verbatim, so it keeps
    -- the acquiring machine's UTC offset; NULL if none was recorded
    start_date_time text
        CHECK (start_date_time IS NULL OR btrim(start_date_time) <> ''),
    -- pglRun.experimentDuration(); NULL if unknown. "< Infinity" also
    -- rejects NaN, which PostgreSQL orders above every other value.
    duration_seconds double precision
        CHECK (duration_seconds IS NULL OR (duration_seconds >= 0 AND duration_seconds < 'Infinity')),

    recorded_at timestamptz NOT NULL DEFAULT statement_timestamp(),

    PRIMARY KEY (session_id, run_index)
);

-- Write-once, and only for completed checkpoints.
CREATE FUNCTION pgl_guard_session_run_summary()
RETURNS trigger
LANGUAGE plpgsql
SET search_path FROM CURRENT
AS $$
DECLARE
    checkpoint_status text;
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION
            'Run summaries are write-once; they cannot be changed or deleted';
    END IF;

    SELECT status INTO checkpoint_status
    FROM session
    WHERE session_id = NEW.session_id;

    IF checkpoint_status IS DISTINCT FROM 'complete' THEN
        RAISE EXCEPTION
            'Run summaries can only be recorded for a completed checkpoint (checkpoint % is %)',
            NEW.session_id, coalesce(checkpoint_status, 'missing');
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER session_run_summary_guard
BEFORE INSERT OR UPDATE OR DELETE ON session_run_summary
FOR EACH ROW EXECUTE FUNCTION pgl_guard_session_run_summary();

REVOKE ALL PRIVILEGES ON TABLE session_run_summary FROM PUBLIC;

COMMENT ON TABLE session_run_summary IS
    'Write-once summary of each behavioral run of a completed checkpoint (main task, trials, task names, start, duration), '
    'cached from its run files so listings need not open them. A missing row means not summarized yet.';

COMMENT ON COLUMN session_run_summary.start_date_time IS
    'The run''s recorded startDateTime (ISO 8601) verbatim, with the acquiring machine''s UTC offset.';
