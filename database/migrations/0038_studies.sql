-- 0038_studies.sql
-- Studies (pglStudy in pglPlan.py; the database viewer's Studies view), and experiment plans renamed
-- study plans (pglStudyPlan).
--
-- Experiment plans become study plans: their kind 'experiment' is now 'study', the column saying which
-- study plan a session or run plan is in is study_plan_id (was experiment_plan_id), and the checks,
-- indexes and triggers of 0025 that named them are made again under the new names. A saved study plan's
-- JSON names its class, pglStudyPlan (was pglExperimentPlan); its stored hash is kept, as a plan saved
-- back unchanged is compared by that hash, not by its JSON (pglDatabase.loadPlan).
--
-- Every plan gets a UUID (plan_uuid), which stays the same whatever the plan is renamed to, so a study
-- refers to its study plan by it.
--
-- A study is run from a study plan: its name (unique), the study plan it follows, the number of subjects
-- it aims for (target_subjects), notes, and who made it and when. study_subjects are the subjects
-- enrolled in it (each a subject of the subjects table, so the same subject its sessions name), with who
-- enrolled them and when. study_sessions are the sessions that belong to it (a session can belong to
-- several studies), with who added them and when. A study is deleted with its enrolled subjects and the
-- list of its sessions; the sessions themselves stay in the database. Deleting a study needs the remove
-- permission (pgl_guard_removal, 0029), as deleting a plan does. A study plan with studies cannot be
-- deleted while they exist (the foreign key): pglDatabase.deletePlan deletes them with it, and refuses
-- when any of them has sessions.
--
-- The migration runner supplies the transaction and search_path.
-- Application access (pglDatabase._grantApplicationAccess): SELECT on the new tables; edit adds studies,
-- enrolls subjects, adds sessions and deletes studies.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

-- ++++++++++++++++++++++++++++++ experiment plans are study plans ++++++++++++++++++++++++++++++
-- what names the old kind goes first: its unique names, the rule that only experiment plans have no
-- experiment plan, and the kind check
DROP INDEX plans_experiment_name;
DROP INDEX plans_name_in_experiment;
ALTER TABLE plans DROP CONSTRAINT plans_in_experiment;
ALTER TABLE plans DROP CONSTRAINT plans_kind_check;

-- a plan keeps its kind (plans_keep_kind, 0023), except here, where the kind itself is renamed
ALTER TABLE plans DISABLE TRIGGER plans_keep_kind;
UPDATE plans SET kind = 'study', plan_json = replace(plan_json, '"pglExperimentPlan"', '"pglStudyPlan"') WHERE kind = 'experiment';
ALTER TABLE plans ENABLE TRIGGER plans_keep_kind;

ALTER TABLE plans RENAME COLUMN experiment_plan_id TO study_plan_id;
ALTER TABLE plans ADD CONSTRAINT plans_kind_check CHECK (kind IN ('run', 'session', 'study'));

-- every session and run plan is in a study plan, and no study plan is in another
ALTER TABLE plans ADD CONSTRAINT plans_in_study_plan CHECK ((kind = 'study') = (study_plan_id IS NULL));

CREATE UNIQUE INDEX plans_study_plan_name ON plans (name) WHERE kind = 'study';
CREATE UNIQUE INDEX plans_name_in_study_plan ON plans (study_plan_id, name) WHERE kind <> 'study';

-- a plan is in a study plan (not another kind), and stays in the one it was made in
DROP TRIGGER plans_check_experiment ON plans;
DROP FUNCTION plans_check_experiment();

CREATE FUNCTION plans_check_study_plan() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' AND NEW.study_plan_id IS DISTINCT FROM OLD.study_plan_id THEN
        RAISE EXCEPTION 'A plan stays in the study plan it was made in (plan %): copy it to another instead.', OLD.plan_id;
    END IF;
    IF NEW.study_plan_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM plans WHERE plan_id = NEW.study_plan_id AND kind = 'study') THEN
        RAISE EXCEPTION 'Plan % must be in a study plan, and plan % is not one.', NEW.plan_id, NEW.study_plan_id;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plans_check_study_plan BEFORE INSERT OR UPDATE OF study_plan_id ON plans
    FOR EACH ROW EXECUTE FUNCTION plans_check_study_plan();

-- a plan holds only plans of its own study plan (a study plan: its own session plans)
DROP TRIGGER plan_members_check_experiment ON plan_members;
DROP FUNCTION plan_members_check_experiment();

CREATE FUNCTION plan_members_check_study_plan() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parentScope bigint;
    memberScope bigint;
BEGIN
    SELECT CASE WHEN kind = 'study' THEN plan_id ELSE study_plan_id END INTO parentScope FROM plans WHERE plan_id = NEW.parent_plan_id;
    SELECT study_plan_id INTO memberScope FROM plans WHERE plan_id = NEW.member_plan_id;
    IF memberScope IS DISTINCT FROM parentScope THEN
        RAISE EXCEPTION 'Plan % cannot hold plan %, which is in another study plan: copy it into this one instead.', NEW.parent_plan_id, NEW.member_plan_id;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plan_members_check_study_plan BEFORE INSERT OR UPDATE ON plan_members
    FOR EACH ROW EXECUTE FUNCTION plan_members_check_study_plan();

-- session plans hold run plans, study plans session plans, and block random run plans ordinary run plans (not blocks)
CREATE OR REPLACE FUNCTION plan_members_check_kinds() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parentKind text;
    memberKind text;
BEGIN
    SELECT kind INTO parentKind FROM plans WHERE plan_id = NEW.parent_plan_id;
    SELECT kind INTO memberKind FROM plans WHERE plan_id = NEW.member_plan_id;
    IF NOT ((parentKind = 'session' AND memberKind = 'run') OR (parentKind = 'study' AND memberKind = 'session') OR (parentKind = 'run' AND memberKind = 'run')) THEN
        RAISE EXCEPTION 'A % plan cannot hold a % plan (session plans hold run plans, study plans hold session plans, blocks hold run plans).', parentKind, memberKind;
    END IF;
    IF parentKind = 'run' THEN
        IF NEW.member_plan_id = NEW.parent_plan_id THEN
            RAISE EXCEPTION 'Block % cannot hold itself.', NEW.parent_plan_id;
        END IF;
        IF EXISTS (SELECT 1 FROM plan_members m WHERE m.parent_plan_id = NEW.member_plan_id) THEN
            RAISE EXCEPTION 'Plan % is a block: block % can hold only ordinary run plans.', NEW.member_plan_id, NEW.parent_plan_id;
        END IF;
        IF EXISTS (SELECT 1 FROM plan_members m JOIN plans p ON p.plan_id = m.parent_plan_id WHERE m.member_plan_id = NEW.parent_plan_id AND p.kind = 'run') THEN
            RAISE EXCEPTION 'Run plan % is in a block, so it cannot be a block itself.', NEW.parent_plan_id;
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

-- ++++++++++++++++++++++++++++++ plan UUIDs ++++++++++++++++++++++++++++++
ALTER TABLE plans ADD COLUMN plan_uuid uuid NOT NULL DEFAULT pg_catalog.gen_random_uuid();
ALTER TABLE plans ADD CONSTRAINT plans_plan_uuid_key UNIQUE (plan_uuid);

-- ++++++++++++++++++++++++++++++ studies ++++++++++++++++++++++++++++++
CREATE TABLE studies (
    study_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    study_uuid uuid NOT NULL UNIQUE DEFAULT pg_catalog.gen_random_uuid(),
    name text NOT NULL UNIQUE CHECK (btrim(name) <> ''),
    -- the study plan it follows
    study_plan_uuid uuid NOT NULL REFERENCES plans (plan_uuid),
    target_subjects integer NOT NULL CHECK (target_subjects >= 1),
    notes text,
    created_by bigint NOT NULL REFERENCES users (user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp()
);

CREATE INDEX studies_study_plan ON studies (study_plan_uuid);

-- a study follows a study plan, not a session or run plan
CREATE FUNCTION studies_check_plan() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM plans WHERE plan_uuid = NEW.study_plan_uuid AND kind = 'study') THEN
        RAISE EXCEPTION 'A study follows a study plan, and plan % is not one.', NEW.study_plan_uuid;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER studies_check_plan BEFORE INSERT OR UPDATE OF study_plan_uuid ON studies
    FOR EACH ROW EXECUTE FUNCTION studies_check_plan();

-- deleting a study needs the remove permission, as deleting a plan does
CREATE TRIGGER a_pgl_guard_removal BEFORE DELETE ON studies
    FOR EACH ROW EXECUTE FUNCTION pgl_guard_removal('studies');

-- the subjects enrolled in a study
CREATE TABLE study_subjects (
    study_id bigint NOT NULL REFERENCES studies (study_id) ON DELETE CASCADE,
    subject_id text NOT NULL REFERENCES subjects (subject_id),
    enrolled_by bigint NOT NULL REFERENCES users (user_id),
    enrolled_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    PRIMARY KEY (study_id, subject_id)
);

CREATE INDEX study_subjects_subject ON study_subjects (subject_id);

-- the sessions that belong to a study (a session can belong to several)
CREATE TABLE study_sessions (
    study_id bigint NOT NULL REFERENCES studies (study_id) ON DELETE CASCADE,
    session_id bigint NOT NULL REFERENCES session (session_id),
    added_by bigint NOT NULL REFERENCES users (user_id),
    added_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    PRIMARY KEY (study_id, session_id)
);

CREATE INDEX study_sessions_session ON study_sessions (session_id);
