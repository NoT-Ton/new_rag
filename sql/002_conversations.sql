-- Additive local study records. No source corpus or old study is overwritten.
CREATE TABLE IF NOT EXISTS raglab.study_snapshots (
    study_hash text PRIMARY KEY, payload jsonb NOT NULL, created_at timestamptz DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.study_trials (
    run_id text NOT NULL, method text NOT NULL, question_id text NOT NULL,
    payload jsonb NOT NULL, updated_at timestamptz DEFAULT now(),
    PRIMARY KEY(run_id, method, question_id)
);
CREATE TABLE IF NOT EXISTS raglab.conversation_turns (
    run_id text NOT NULL, method text NOT NULL, conversation_id text NOT NULL,
    turn_index integer NOT NULL CHECK(turn_index > 0), question_hash text NOT NULL,
    payload jsonb NOT NULL, created_at timestamptz DEFAULT now(),
    PRIMARY KEY(run_id, method, conversation_id, turn_index)
);
