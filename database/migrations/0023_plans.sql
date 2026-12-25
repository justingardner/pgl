-- 0023_plans.sql
-- Run, session and experiment plans (pglPlan in pglPlan.py): what the
-- launcher runs. A run plan says how to start one run (the task, its
-- parameters and the settings to use); a session plan lists the run plans of
-- a session in order; an experiment plan lists the session plans a subject
-- runs, in order.
--
-- Each plan is a named record, like a pipeline recipe (0019): its settings as
-- JSON, a hash of them and of its members (so an edit made from an older copy
-- is refused rather than overwriting someone else's), and who made and last
-- changed it. Unlike sessions and checkpoints, plans are mutable. Names are
-- unique across all plans, whatever their kind.
--
-- Plans are shared: a run plan can be in several session plans (or several
-- times in one), and a session plan in several experiment plans. The plans a
-- plan holds are rows of plan_members, in order, rather than part of its
-- JSON, so they refer to plans by ID and survive renames. A plan that another
-- holds cannot be deleted; deleting a plan removes only its own member rows.
--
-- The migration runner supplies the transaction and search_path.
-- Application access is SELECT/INSERT/UPDATE/DELETE on both tables.

CREATE TABLE plans (
    plan_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('run', 'session', 'experiment')),
    name text NOT NULL UNIQUE CHECK (btrim(name) <> ''),
    description text,
    plan_json text NOT NULL,
    plan_hash text NOT NULL CHECK (plan_hash ~ '^[0-9a-f]{64}$'),
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    updated_by bigint NOT NULL REFERENCES users(user_id),
    updated_at timestamptz NOT NULL DEFAULT statement_timestamp()
);

-- a plan keeps its kind: the plans that hold it, and those it holds, depend on it
CREATE FUNCTION plans_keep_kind() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.kind <> OLD.kind THEN
        RAISE EXCEPTION 'A plan cannot change its kind (plan %, % to %).', OLD.plan_id, OLD.kind, NEW.kind;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plans_keep_kind BEFORE UPDATE OF kind ON plans
    FOR EACH ROW EXECUTE FUNCTION plans_keep_kind();

CREATE TABLE plan_members (
    parent_plan_id bigint NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    -- order within the parent, from 0
    position integer NOT NULL CHECK (position >= 0),
    member_plan_id bigint NOT NULL REFERENCES plans(plan_id) ON DELETE RESTRICT,
    PRIMARY KEY (parent_plan_id, position)
);

CREATE INDEX plan_members_member ON plan_members(member_plan_id);

-- session plans hold run plans, and experiment plans hold session plans
CREATE FUNCTION plan_members_check_kinds() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parentKind text;
    memberKind text;
BEGIN
    SELECT kind INTO parentKind FROM plans WHERE plan_id = NEW.parent_plan_id;
    SELECT kind INTO memberKind FROM plans WHERE plan_id = NEW.member_plan_id;
    IF NOT ((parentKind = 'session' AND memberKind = 'run') OR (parentKind = 'experiment' AND memberKind = 'session')) THEN
        RAISE EXCEPTION 'A % plan cannot hold a % plan (session plans hold run plans, experiment plans hold session plans).', parentKind, memberKind;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plan_members_check_kinds BEFORE INSERT OR UPDATE ON plan_members
    FOR EACH ROW EXECUTE FUNCTION plan_members_check_kinds();
