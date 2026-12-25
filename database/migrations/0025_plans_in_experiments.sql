-- 0025_plans_in_experiments.sql
-- Session and run plans now live within an experiment plan
-- (experiment_plan_id) instead of being shared by all of them. Experiment
-- plans' names are unique among experiment plans; a session or run plan's
-- name is unique within its experiment plan (across its session and run
-- plans), so another experiment plan can use the same names. A plan holds only
-- plans of its own experiment plan: an experiment plan its session plans, a
-- session plan its experiment plan's run plans. A plan stays in the experiment
-- plan it was made in; plans are copied from one experiment plan to another
-- (pglDatabase.copyPlans), and deleting an experiment plan deletes its plans
-- (pglDatabase.deletePlan).
--
-- Plans saved before: a session plan goes to the experiment plan holding it,
-- and each further experiment plan holding it gets (and then holds) a copy of
-- it, with its run plans and run order. A run plan goes to the experiment plan
-- of the session plans holding it, likewise copied for each further experiment
-- plan. Plans that no experiment plan holds, directly or through a session
-- plan, go to an experiment plan made for them, "Plans without an experiment".
--
-- The migration runner supplies the transaction and search_path.
-- A run plan can now hold run plans too: a block random run plan
-- (pglBlockRandomRunPlan) lists the ordinary run plans a scheduler chooses
-- among for its runs. A block holds no blocks.
--
-- Application access is unchanged (0023, 0024).

ALTER TABLE plans ADD COLUMN experiment_plan_id bigint REFERENCES plans(plan_id);

-- names are unique per experiment plan now (the indexes below), not across all plans
ALTER TABLE plans DROP CONSTRAINT plans_name_key;

DO $$
DECLARE
    pair record;
    owner bigint;
    copyID bigint;
    unsortedID bigint;
    unsortedName text := 'Plans without an experiment';
    unsortedJSON text;
    suffix integer := 1;
BEGIN
    -- each session plan to the experiment plans holding it: the first owns it, each further one gets a copy
    -- (with its run plans and run order) and holds that instead
    FOR pair IN
        SELECT DISTINCT m.parent_plan_id AS experiment_id, m.member_plan_id AS plan_id
        FROM plan_members m JOIN plans parent ON parent.plan_id = m.parent_plan_id
        WHERE parent.kind = 'experiment' ORDER BY 1, 2
    LOOP
        SELECT experiment_plan_id INTO owner FROM plans WHERE plan_id = pair.plan_id;
        IF owner IS NULL THEN
            UPDATE plans SET experiment_plan_id = pair.experiment_id WHERE plan_id = pair.plan_id;
        ELSIF owner <> pair.experiment_id THEN
            INSERT INTO plans (kind, name, description, plan_json, plan_hash, created_by, created_at, updated_by, updated_at, experiment_plan_id)
                SELECT kind, name, description, plan_json, plan_hash, created_by, created_at, updated_by, updated_at, pair.experiment_id
                FROM plans WHERE plan_id = pair.plan_id
                RETURNING plan_id INTO copyID;
            INSERT INTO plan_members (parent_plan_id, position, member_plan_id)
                SELECT copyID, position, member_plan_id FROM plan_members WHERE parent_plan_id = pair.plan_id;
            INSERT INTO plan_order (parent_plan_id, slot, member_plan_id)
                SELECT copyID, slot, member_plan_id FROM plan_order WHERE parent_plan_id = pair.plan_id;
            UPDATE plan_members SET member_plan_id = copyID WHERE parent_plan_id = pair.experiment_id AND member_plan_id = pair.plan_id;
        END IF;
    END LOOP;

    -- an experiment plan for the session plans no experiment plan holds, and the run plans no session plan holds
    IF EXISTS (SELECT 1 FROM plans p WHERE p.experiment_plan_id IS NULL AND
               (p.kind = 'session' OR (p.kind = 'run' AND NOT EXISTS (SELECT 1 FROM plan_members m WHERE m.member_plan_id = p.plan_id)))) THEN
        WHILE EXISTS (SELECT 1 FROM plans WHERE kind = 'experiment' AND name = unsortedName) LOOP
            suffix := suffix + 1;
            unsortedName := 'Plans without an experiment ' || suffix;
        END LOOP;
        unsortedJSON := json_build_object('__class__', 'pglExperimentPlan', 'name', unsortedName,
            'description', 'The plans no experiment plan held when plans moved into experiment plans', 'sessionPlans', json_build_array())::text;
        INSERT INTO plans (kind, name, description, plan_json, plan_hash, created_by, updated_by)
            SELECT 'experiment', unsortedName, 'The plans no experiment plan held when plans moved into experiment plans', unsortedJSON,
                   encode(sha256(convert_to(unsortedJSON || E'\n[]', 'UTF8')), 'hex'), created_by, created_by
            FROM plans WHERE experiment_plan_id IS NULL AND kind <> 'experiment' ORDER BY plan_id LIMIT 1
            RETURNING plan_id INTO unsortedID;
        UPDATE plans SET experiment_plan_id = unsortedID WHERE kind = 'session' AND experiment_plan_id IS NULL;
    END IF;

    -- each run plan to the experiment plans of the session plans holding it: the first owns it, each further one
    -- gets a copy (one per experiment plan, with the same name, which no other plan there has) that its session plans use
    FOR pair IN
        SELECT DISTINCT s.experiment_plan_id AS experiment_id, m.parent_plan_id AS session_id, m.member_plan_id AS plan_id
        FROM plan_members m JOIN plans s ON s.plan_id = m.parent_plan_id
        WHERE s.kind = 'session' ORDER BY 1, 2, 3
    LOOP
        SELECT experiment_plan_id INTO owner FROM plans WHERE plan_id = pair.plan_id;
        IF owner IS NULL THEN
            UPDATE plans SET experiment_plan_id = pair.experiment_id WHERE plan_id = pair.plan_id;
        ELSIF owner <> pair.experiment_id THEN
            copyID := NULL;
            SELECT c.plan_id INTO copyID FROM plans c JOIN plans r ON r.plan_id = pair.plan_id
                WHERE c.experiment_plan_id = pair.experiment_id AND c.kind = 'run' AND c.name = r.name;
            IF copyID IS NULL THEN
                INSERT INTO plans (kind, name, description, plan_json, plan_hash, created_by, created_at, updated_by, updated_at, experiment_plan_id)
                    SELECT kind, name, description, plan_json, plan_hash, created_by, created_at, updated_by, updated_at, pair.experiment_id
                    FROM plans WHERE plan_id = pair.plan_id
                    RETURNING plan_id INTO copyID;
            END IF;
            -- its members first: the run order may only use members
            UPDATE plan_members SET member_plan_id = copyID WHERE parent_plan_id = pair.session_id AND member_plan_id = pair.plan_id;
            UPDATE plan_order SET member_plan_id = copyID WHERE parent_plan_id = pair.session_id AND member_plan_id = pair.plan_id;
        END IF;
    END LOOP;

    UPDATE plans SET experiment_plan_id = unsortedID WHERE kind = 'run' AND experiment_plan_id IS NULL;
END;
$$;

-- every session and run plan is in an experiment plan, and no experiment plan is in another
ALTER TABLE plans ADD CONSTRAINT plans_in_experiment CHECK ((kind = 'experiment') = (experiment_plan_id IS NULL));

CREATE UNIQUE INDEX plans_experiment_name ON plans (name) WHERE kind = 'experiment';
CREATE UNIQUE INDEX plans_name_in_experiment ON plans (experiment_plan_id, name) WHERE kind <> 'experiment';

-- a plan is in an experiment plan (not another kind), and stays in the one it was made in
CREATE FUNCTION plans_check_experiment() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' AND NEW.experiment_plan_id IS DISTINCT FROM OLD.experiment_plan_id THEN
        RAISE EXCEPTION 'A plan stays in the experiment plan it was made in (plan %): copy it to another instead.', OLD.plan_id;
    END IF;
    IF NEW.experiment_plan_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM plans WHERE plan_id = NEW.experiment_plan_id AND kind = 'experiment') THEN
        RAISE EXCEPTION 'Plan % must be in an experiment plan, and plan % is not one.', NEW.plan_id, NEW.experiment_plan_id;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plans_check_experiment BEFORE INSERT OR UPDATE OF experiment_plan_id ON plans
    FOR EACH ROW EXECUTE FUNCTION plans_check_experiment();

-- a plan holds only plans of its own experiment plan (an experiment plan: its own session plans)
CREATE FUNCTION plan_members_check_experiment() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parentScope bigint;
    memberScope bigint;
BEGIN
    SELECT CASE WHEN kind = 'experiment' THEN plan_id ELSE experiment_plan_id END INTO parentScope FROM plans WHERE plan_id = NEW.parent_plan_id;
    SELECT experiment_plan_id INTO memberScope FROM plans WHERE plan_id = NEW.member_plan_id;
    IF memberScope IS DISTINCT FROM parentScope THEN
        RAISE EXCEPTION 'Plan % cannot hold plan %, which is in another experiment plan: copy it into this one instead.', NEW.parent_plan_id, NEW.member_plan_id;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plan_members_check_experiment BEFORE INSERT OR UPDATE ON plan_members
    FOR EACH ROW EXECUTE FUNCTION plan_members_check_experiment();

-- session plans hold run plans, experiment plans session plans, and block random run plans ordinary run plans (not blocks)
CREATE OR REPLACE FUNCTION plan_members_check_kinds() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parentKind text;
    memberKind text;
BEGIN
    SELECT kind INTO parentKind FROM plans WHERE plan_id = NEW.parent_plan_id;
    SELECT kind INTO memberKind FROM plans WHERE plan_id = NEW.member_plan_id;
    IF NOT ((parentKind = 'session' AND memberKind = 'run') OR (parentKind = 'experiment' AND memberKind = 'session') OR (parentKind = 'run' AND memberKind = 'run')) THEN
        RAISE EXCEPTION 'A % plan cannot hold a % plan (session plans hold run plans, experiment plans hold session plans, blocks hold run plans).', parentKind, memberKind;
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
