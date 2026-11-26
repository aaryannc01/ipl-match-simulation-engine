-- Match-state feature layer built entirely with SQL window functions.
-- Every row is one delivery with the state of the match *before* that ball was bowled,
-- plus the observed 8-class outcome label.

CREATE OR REPLACE VIEW v_delivery_state AS
WITH d AS (
    SELECT
        f.*,
        CASE WHEN f.wides = 0 AND f.noballs = 0 THEN 1 ELSE 0 END AS is_legal,
        CASE WHEN f.wides = 0 THEN 1 ELSE 0 END                    AS is_faced,
        CASE WHEN f.is_wicket THEN 1 ELSE 0 END                    AS wkt
    FROM fact_delivery f
    WHERE f.innings_no IN (1, 2)
),
cum AS (
    SELECT
        d.*,
        COALESCE(SUM(runs_total) OVER w_inn, 0) AS runs_before,
        COALESCE(SUM(wkt)        OVER w_inn, 0) AS wickets_before,
        COALESCE(SUM(is_legal)   OVER w_inn, 0) AS legal_balls_before,
        COALESCE(SUM(is_faced) OVER (
            PARTITION BY match_id, innings_no, batter_id ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)   AS batter_balls_before,
        COALESCE(SUM(runs_batter) OVER (
            PARTITION BY match_id, innings_no, batter_id ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)   AS batter_runs_before,
        COALESCE(SUM(is_legal) OVER (
            PARTITION BY match_id, innings_no, bowler_id ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)   AS bowler_balls_before,
        COALESCE(SUM(runs_total) OVER (
            PARTITION BY match_id, innings_no, bowler_id ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)   AS bowler_runs_before
    FROM d
    WINDOW w_inn AS (PARTITION BY match_id, innings_no ORDER BY seq
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
),
part AS (
    SELECT
        cum.*,
        COALESCE(SUM(runs_total) OVER (
            PARTITION BY match_id, innings_no, wickets_before ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)   AS partnership_runs_before
    FROM cum
)
SELECT
    p.match_id,
    p.innings_no,
    p.seq,
    m.season,
    m.match_date,
    m.venue_id,
    i.batting_team_id,
    i.bowling_team_id,
    p.batter_id,
    p.non_striker_id,
    p.bowler_id,
    p.over_no,
    LEAST(GREATEST(p.legal_balls_before - 6 * p.over_no, 0), 5)      AS ball_in_over,
    p.legal_balls_before,
    120 - p.legal_balls_before                                       AS balls_remaining,
    p.runs_before,
    p.wickets_before,
    CASE WHEN p.legal_balls_before > 0
         THEN p.runs_before * 6.0 / p.legal_balls_before ELSE 0 END  AS current_run_rate,
    i.target_runs,
    CASE WHEN p.innings_no = 2 THEN i.target_runs - p.runs_before END AS runs_needed,
    CASE WHEN p.innings_no = 2 THEN
         (i.target_runs - p.runs_before) * 6.0 / GREATEST(120 - p.legal_balls_before, 1)
    END                                                              AS required_run_rate,
    CASE WHEN p.over_no < 6 THEN 'powerplay'
         WHEN p.over_no < 15 THEN 'middle'
         ELSE 'death' END                                            AS phase,
    p.batter_balls_before,
    p.batter_runs_before,
    p.partnership_runs_before,
    p.bowler_balls_before,
    p.bowler_runs_before,
    p.runs_total,
    p.is_legal,
    p.is_wicket,
    -- 8-class outcome label
    CASE
        WHEN p.is_wicket                    THEN 6   -- wicket
        WHEN p.wides > 0 OR p.noballs > 0   THEN 7   -- extra (illegal delivery)
        WHEN p.runs_total = 0               THEN 0
        WHEN p.runs_total = 1               THEN 1
        WHEN p.runs_total = 2               THEN 2
        WHEN p.runs_total = 3               THEN 3
        WHEN p.runs_total IN (4, 5)         THEN 4
        ELSE 5                                         -- 6+
    END                                                              AS outcome,
    (m.method IS NULL AND m.overs_limit = 20
        AND COALESCE(i.target_overs, 20) = 20)                       AS is_full_match
FROM part p
JOIN dim_match m ON m.match_id = p.match_id
JOIN innings   i ON i.match_id = p.match_id AND i.innings_no = p.innings_no;


-- Innings-level summary used for evaluation and the dashboard.
CREATE OR REPLACE VIEW v_innings_summary AS
SELECT
    f.match_id,
    f.innings_no,
    i.batting_team_id,
    i.bowling_team_id,
    SUM(f.runs_total)                                         AS total_runs,
    SUM(CASE WHEN f.is_wicket THEN 1 ELSE 0 END)              AS wickets,
    SUM(CASE WHEN f.wides = 0 AND f.noballs = 0 THEN 1 ELSE 0 END) AS legal_balls
FROM fact_delivery f
JOIN innings i USING (match_id, innings_no)
WHERE f.innings_no IN (1, 2)
GROUP BY ALL;


-- Over-level bowling decisions (who bowled which over) for the strategy backtest.
CREATE OR REPLACE VIEW v_over_bowler AS
SELECT
    match_id,
    innings_no,
    over_no,
    ARG_MIN(bowler_id, seq)                   AS bowler_id,
    SUM(runs_total)                           AS runs_conceded,
    SUM(CASE WHEN is_wicket THEN 1 ELSE 0 END) AS wickets
FROM fact_delivery
WHERE innings_no IN (1, 2)
GROUP BY match_id, innings_no, over_no;
