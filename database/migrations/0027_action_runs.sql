-- 0027_action_runs.sql
-- Pipelines being run on a session by a pglActionRunner (pglActionRunner.py), so that whoever
-- watches (the database viewer, on any computer) can see what each run is doing, and cancel it.
--
-- A run is started by inserting its row ('starting'), with what to run: the pipeline (its ID,
-- name and the hash of the recipe chosen), the input checkpoint, the name of the checkpoint to
-- save and the runner's own settings. The runner's process then claims the row ('running'),
-- recording where it runs (host, pid and the process's start time, so a reused pid is not
-- mistaken for it), and updates it as it goes: the step running, the steps done, progress text
-- and a heartbeat. It ends the row as 'succeeded' (with the checkpoint saved), 'failed' (with
-- why) or 'cancelled'. A run whose heartbeat stops without an ending is shown as lost; that is
-- worked out by readers from the heartbeat (server time, so clocks need not agree), not stored.
--
-- Cancel sets cancel_requested; the runner reads it with each heartbeat, so cancelling works
-- wherever the run is. Ended runs stay as records; dismissed hides one from the viewer.
--
-- The migration runner supplies the transaction and search_path.
-- Application access is SELECT/INSERT/UPDATE (pglDatabase._grantApplicationAccess).

CREATE TABLE action_runs (
    run_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('pipeline')),
    -- the kind of pglActionRunner, e.g. 'local' (a process on the computer that started it)
    runner text NOT NULL CHECK (btrim(runner) <> ''),
    input_session_id bigint NOT NULL REFERENCES session(session_id),
    -- the pipeline as chosen: a catalog entry can later change or be deleted, so its name and recipe hash are kept
    pipeline_id bigint,
    pipeline_name text NOT NULL,
    recipe_hash text NOT NULL CHECK (recipe_hash ~ '^[0-9a-f]{64}$'),
    checkpoint_name text,
    -- the runner's settings (JSON): what the process needs to run it
    configuration_json text NOT NULL,
    state text NOT NULL DEFAULT 'starting' CHECK (state IN ('starting', 'running', 'succeeded', 'failed', 'cancelled')),
    host text,
    pid integer,
    -- the process's start time (seconds since the epoch, as the operating system reports it)
    process_started_at double precision,
    pgl_version text,
    log_path text,
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    started_at timestamptz,
    heartbeat_at timestamptz,
    finished_at timestamptz,
    -- what it is doing: the step running (0-based, of step_count), when it started, the steps so far (JSON), progress
    step_count integer CHECK (step_count >= 0),
    step_index integer CHECK (step_index >= 0),
    step_name text,
    step_started_at timestamptz,
    steps_json text,
    progress_fraction double precision CHECK (progress_fraction >= 0 AND progress_fraction <= 1),
    progress_text text,
    cancel_requested boolean NOT NULL DEFAULT false,
    result_session_id bigint REFERENCES session(session_id),
    error text,
    dismissed boolean NOT NULL DEFAULT false
);

CREATE INDEX action_runs_input ON action_runs(input_session_id);
CREATE INDEX action_runs_shown ON action_runs(state) WHERE NOT dismissed;
