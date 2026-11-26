"""Load training data from the warehouse and build id vocabularies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ipl_engine import config
from ipl_engine.model.features import features_from_frame
from ipl_engine.warehouse.ingest import connect

STATE_QUERY = """
SELECT *
FROM v_delivery_state
WHERE is_full_match
ORDER BY match_date, match_id, innings_no, seq
"""


def load_deliveries(con=None) -> pd.DataFrame:
    own = con is None
    con = con or connect()
    df = con.execute(STATE_QUERY).df()
    if own:
        con.close()
    return df


def split_mask(df: pd.DataFrame, seasons: tuple[int, int]) -> np.ndarray:
    return ((df["season"] >= seasons[0]) & (df["season"] <= seasons[1])).to_numpy()


def build_vocab(ids: pd.Series, min_count: int) -> dict[str, int]:
    """Map ids seen at least ``min_count`` times to 1..V; index 0 is reserved for unknown."""
    counts = ids.value_counts()
    keep = counts[counts >= min_count].index
    return {pid: i + 1 for i, pid in enumerate(sorted(keep))}


@dataclass
class Encoded:
    batter: np.ndarray
    bowler: np.ndarray
    venue: np.ndarray
    numeric: np.ndarray
    y: np.ndarray


def encode(df: pd.DataFrame, batter_vocab: dict, bowler_vocab: dict, venue_vocab: dict) -> Encoded:
    return Encoded(
        batter=df["batter_id"].map(batter_vocab).fillna(0).astype(np.int64).to_numpy().copy(),
        bowler=df["bowler_id"].map(bowler_vocab).fillna(0).astype(np.int64).to_numpy().copy(),
        venue=df["venue_id"].astype(str).map(venue_vocab).fillna(0).astype(np.int64).to_numpy().copy(),
        numeric=features_from_frame(df),
        y=df["outcome"].astype(np.int64).to_numpy().copy(),
    )


def bowler_phase_usage(con, max_season: int) -> dict[str, list[float]]:
    """Share of each bowler's overs bowled in powerplay / middle / death (smoothed)."""
    rows = con.execute(
        """
        SELECT o.bowler_id,
               SUM(CASE WHEN o.over_no < 6 THEN 1 ELSE 0 END) AS pp,
               SUM(CASE WHEN o.over_no BETWEEN 6 AND 14 THEN 1 ELSE 0 END) AS mid,
               SUM(CASE WHEN o.over_no >= 15 THEN 1 ELSE 0 END) AS death
        FROM v_over_bowler o JOIN dim_match m USING (match_id)
        WHERE m.season <= ?
        GROUP BY o.bowler_id
        """,
        [max_season],
    ).fetchall()
    usage = {}
    for pid, pp, mid, death in rows:
        # Normalise by phase length (6 / 9 / 5 overs) so values are per-over propensities
        v = np.array([pp / 6, mid / 9, death / 5], dtype=float) + 0.5
        usage[pid] = (v / v.sum()).round(4).tolist()
    return usage


def extra_runs_distribution(df: pd.DataFrame) -> list[float]:
    """Empirical distribution of runs scored on wides / no-balls (0..7)."""
    runs = df.loc[df["outcome"] == config.EXTRA_CLASS, "runs_total"].clip(0, 7)
    hist = np.bincount(runs, minlength=8).astype(float)
    return (hist / hist.sum()).round(6).tolist()
