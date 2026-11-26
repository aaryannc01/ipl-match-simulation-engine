-- IPL ball-by-ball warehouse (DuckDB, ANSI SQL)
-- Star schema: dimensions for matches, players, venues, teams; one fact table of deliveries.

CREATE TABLE IF NOT EXISTS dim_team (
    team_id     INTEGER PRIMARY KEY,
    team_name   VARCHAR NOT NULL UNIQUE      -- franchise name, normalised across rebrands
);

CREATE TABLE IF NOT EXISTS dim_venue (
    venue_id    INTEGER PRIMARY KEY,
    venue_name  VARCHAR NOT NULL UNIQUE,     -- normalised ground name
    city        VARCHAR
);

CREATE TABLE IF NOT EXISTS dim_player (
    player_id   VARCHAR PRIMARY KEY,         -- Cricsheet registry id
    player_name VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_match (
    match_id        INTEGER PRIMARY KEY,
    season          INTEGER NOT NULL,
    match_date      DATE NOT NULL,
    venue_id        INTEGER REFERENCES dim_venue(venue_id),
    team1_id        INTEGER REFERENCES dim_team(team_id),
    team2_id        INTEGER REFERENCES dim_team(team_id),
    toss_winner_id  INTEGER REFERENCES dim_team(team_id),
    toss_decision   VARCHAR,
    winner_id       INTEGER REFERENCES dim_team(team_id),  -- NULL for tie / no result
    result          VARCHAR,                 -- 'normal' | 'tie' | 'no result'
    method          VARCHAR,                 -- e.g. 'D/L' when rain-adjusted
    overs_limit     INTEGER,
    stage           VARCHAR
);

CREATE TABLE IF NOT EXISTS match_player (
    match_id    INTEGER REFERENCES dim_match(match_id),
    team_id     INTEGER REFERENCES dim_team(team_id),
    player_id   VARCHAR REFERENCES dim_player(player_id),
    squad_order INTEGER                      -- order listed in the XI
);

CREATE TABLE IF NOT EXISTS innings (
    match_id        INTEGER REFERENCES dim_match(match_id),
    innings_no      INTEGER,                 -- 1 or 2 (super overs excluded)
    batting_team_id INTEGER REFERENCES dim_team(team_id),
    bowling_team_id INTEGER REFERENCES dim_team(team_id),
    target_runs     INTEGER,                 -- NULL in first innings
    target_overs    DOUBLE,
    PRIMARY KEY (match_id, innings_no)
);

CREATE TABLE IF NOT EXISTS fact_delivery (
    match_id      INTEGER,
    innings_no    INTEGER,
    seq           INTEGER,                   -- delivery sequence within innings (incl. extras)
    over_no       INTEGER,                   -- 0-based over
    batter_id     VARCHAR,
    non_striker_id VARCHAR,
    bowler_id     VARCHAR,
    runs_batter   INTEGER,
    runs_extras   INTEGER,
    runs_total    INTEGER,
    wides         INTEGER,
    noballs       INTEGER,
    byes          INTEGER,
    legbyes       INTEGER,
    penalty       INTEGER,
    is_wicket     BOOLEAN,
    player_out_id VARCHAR,
    wicket_kind   VARCHAR,
    PRIMARY KEY (match_id, innings_no, seq)
);
