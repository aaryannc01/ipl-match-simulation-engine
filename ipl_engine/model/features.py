"""Numeric feature construction shared by training and the Monte Carlo simulator.

Keeping one implementation guarantees the simulator feeds the network exactly the
same representation it was trained on.
"""
from __future__ import annotations

import numpy as np

NUMERIC_FEATURES = [
    "is_second_innings", "legal_balls", "ball_in_over", "wickets", "runs", "current_run_rate",
    "balls_remaining", "target", "runs_needed", "required_run_rate", "batter_balls",
    "batter_runs", "partnership_runs", "bowler_balls", "bowler_runs", "season",
    "phase_powerplay", "phase_middle", "phase_death",
]
N_NUMERIC = len(NUMERIC_FEATURES)


def numeric_features(
    innings_no: np.ndarray,
    legal_balls: np.ndarray,
    wickets: np.ndarray,
    runs: np.ndarray,
    target: np.ndarray,
    batter_balls: np.ndarray,
    batter_runs: np.ndarray,
    partnership: np.ndarray,
    bowler_balls: np.ndarray,
    bowler_runs: np.ndarray,
    season: np.ndarray,
) -> np.ndarray:
    """Return a float32 matrix [N, N_NUMERIC]. ``target`` is ignored where innings_no == 1."""
    n = len(legal_balls)
    legal = legal_balls.astype(np.float32)
    second = (innings_no == 2).astype(np.float32)
    balls_rem = np.maximum(120.0 - legal, 0.0)
    over = np.minimum(legal // 6, 19)
    crr = np.where(legal > 0, runs * 6.0 / np.maximum(legal, 1), 0.0)
    tgt = np.where(second > 0, np.nan_to_num(target.astype(np.float32)), 0.0)
    need = np.where(second > 0, tgt - runs, 0.0)
    rrr = np.where(second > 0, need * 6.0 / np.maximum(balls_rem, 1.0), 0.0)

    out = np.empty((n, N_NUMERIC), dtype=np.float32)
    out[:, 0] = second
    out[:, 1] = legal / 120.0
    out[:, 2] = (legal % 6) / 5.0
    out[:, 3] = wickets / 10.0
    out[:, 4] = runs / 200.0
    out[:, 5] = np.clip(crr / 12.0, 0, 3)
    out[:, 6] = balls_rem / 120.0
    out[:, 7] = tgt / 200.0
    out[:, 8] = np.clip(need / 200.0, -0.5, 1.5)
    out[:, 9] = np.clip(rrr / 15.0, -1, 3)
    out[:, 10] = np.clip(batter_balls / 60.0, 0, 2)
    out[:, 11] = np.clip(batter_runs / 100.0, 0, 2)
    out[:, 12] = np.clip(partnership / 100.0, 0, 2)
    out[:, 13] = bowler_balls / 24.0
    out[:, 14] = np.clip(bowler_runs / 50.0, 0, 2)
    out[:, 15] = (season - 2008) / 20.0
    out[:, 16] = over < 6
    out[:, 17] = (over >= 6) & (over < 15)
    out[:, 18] = over >= 15
    return out


def features_from_frame(df) -> np.ndarray:
    """Build numeric features from rows of the SQL view ``v_delivery_state``."""
    return numeric_features(
        innings_no=df["innings_no"].to_numpy(),
        legal_balls=df["legal_balls_before"].to_numpy(),
        wickets=df["wickets_before"].to_numpy(),
        runs=df["runs_before"].to_numpy(),
        target=df["target_runs"].fillna(0).to_numpy(),
        batter_balls=df["batter_balls_before"].to_numpy(),
        batter_runs=df["batter_runs_before"].to_numpy(),
        partnership=df["partnership_runs_before"].to_numpy(),
        bowler_balls=df["bowler_balls_before"].to_numpy(),
        bowler_runs=df["bowler_runs_before"].to_numpy(),
        season=df["season"].to_numpy(),
    )
