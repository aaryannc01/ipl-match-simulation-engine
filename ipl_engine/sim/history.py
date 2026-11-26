"""Reconstruct a MatchContext at any over of a historical match from the warehouse."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ipl_engine.sim.state import InningsState, MatchContext, TeamSheet


@dataclass
class MatchInfo:
    match_id: int
    season: int
    date: str
    venue_id: int
    venue: str
    team_first: str
    team_second: str
    winner: str | None
    result: str
    first_total: int | None
    second_total: int | None


class HistoryStore:
    """Thin read layer over the warehouse used by the API, dashboard and backtests."""

    def __init__(self, con) -> None:
        self.con = con
        self._cache: dict[int, pd.DataFrame] = {}

    def list_matches(self, season: int | None = None, full_only: bool = True) -> pd.DataFrame:
        q = """
        SELECT m.match_id, m.season, m.match_date, v.venue_name AS venue,
               t1.team_name AS team_first, t2.team_name AS team_second,
               w.team_name AS winner, m.result, m.method,
               s1.total_runs AS first_total, s2.total_runs AS second_total
        FROM dim_match m
        JOIN dim_venue v USING (venue_id)
        JOIN innings i1 ON i1.match_id = m.match_id AND i1.innings_no = 1
        JOIN innings i2 ON i2.match_id = m.match_id AND i2.innings_no = 2
        JOIN dim_team t1 ON t1.team_id = i1.batting_team_id
        JOIN dim_team t2 ON t2.team_id = i2.batting_team_id
        LEFT JOIN dim_team w ON w.team_id = m.winner_id
        LEFT JOIN v_innings_summary s1 ON s1.match_id = m.match_id AND s1.innings_no = 1
        LEFT JOIN v_innings_summary s2 ON s2.match_id = m.match_id AND s2.innings_no = 2
        WHERE (? IS NULL OR m.season = ?)
        """
        if full_only:
            q += " AND m.method IS NULL AND m.overs_limit = 20 AND COALESCE(i2.target_overs, 20) = 20"
        q += " ORDER BY m.match_date, m.match_id"
        return self.con.execute(q, [season, season]).df()

    def info(self, match_id: int) -> MatchInfo:
        df = self.list_matches(full_only=False)
        r = df[df.match_id == match_id]
        if r.empty:
            raise KeyError(f"match {match_id} not found")
        r = r.iloc[0]
        vid = self.con.execute("SELECT venue_id FROM dim_match WHERE match_id = ?", [match_id]).fetchone()[0]
        return MatchInfo(int(r.match_id), int(r.season), str(r.match_date)[:10], int(vid), r.venue,
                         r.team_first, r.team_second, r.winner if isinstance(r.winner, str) else None,
                         r.result, _int(r.first_total), _int(r.second_total))

    def deliveries(self, match_id: int) -> pd.DataFrame:
        if match_id not in self._cache:
            self._cache[match_id] = self.con.execute(
                "SELECT * FROM fact_delivery WHERE match_id = ? AND innings_no IN (1, 2) "
                "ORDER BY innings_no, seq", [match_id]).df()
        return self._cache[match_id]

    def _squad(self, match_id: int, team: str) -> list[str]:
        rows = self.con.execute(
            """SELECT mp.player_id FROM match_player mp JOIN dim_team t USING (team_id)
               WHERE mp.match_id = ? AND t.team_name = ? ORDER BY squad_order""",
            [match_id, team]).fetchall()
        return [r[0] for r in rows]

    def _sheet(self, match_id: int, team: str, bat_inn: pd.DataFrame, bowl_inn: pd.DataFrame) -> TeamSheet:
        order: list[str] = []
        for b, ns in zip(bat_inn.batter_id, bat_inn.non_striker_id):
            for p in (b, ns):
                if p not in order:
                    order.append(p)
        for p in self._squad(match_id, team):
            if p not in order:
                order.append(p)
        bowlers = list(dict.fromkeys(bowl_inn.bowler_id))
        return TeamSheet(team=team, batting_order=order[:11], bowlers=bowlers)

    def context_at(self, match_id: int, innings_no: int, over_no: int) -> MatchContext:
        """Match state at the *start* of ``over_no`` (0-based) of ``innings_no``."""
        info = self.info(match_id)
        d = self.deliveries(match_id)
        inn1, inn2 = d[d.innings_no == 1], d[d.innings_no == 2]
        first = self._sheet(match_id, info.team_first, inn1, inn2)
        second = self._sheet(match_id, info.team_second, inn2, inn1)

        inn = d[d.innings_no == innings_no]
        before = inn[inn.over_no < over_no]
        at = inn[inn.over_no >= over_no]
        legal = (before.wides == 0) & (before.noballs == 0)
        faced = before.wides == 0
        target = None
        if innings_no == 2:
            tr = self.con.execute("SELECT target_runs FROM innings WHERE match_id=? AND innings_no=2",
                                  [match_id]).fetchone()
            target = int(tr[0]) if tr and tr[0] is not None else int(inn1.runs_total.sum()) + 1

        wk_seq = before.loc[before.is_wicket, "seq"]
        part_runs = int(before.loc[before.seq > (wk_seq.max() if len(wk_seq) else 0), "runs_total"].sum())
        if len(at):
            striker, non_striker = at.iloc[0].batter_id, at.iloc[0].non_striker_id
        elif len(before):
            striker, non_striker = before.iloc[-1].batter_id, before.iloc[-1].non_striker_id
        else:
            striker = non_striker = None
        last_bowler = None
        prev = before[before.over_no == over_no - 1]
        if len(prev):
            last_bowler = prev.iloc[0].bowler_id

        st = InningsState(
            innings_no=innings_no,
            runs=int(before.runs_total.sum()),
            wickets=int(before.is_wicket.sum()),
            legal_balls=int(legal.sum()),
            target=target,
            striker=striker,
            non_striker=non_striker,
            dismissed=[p for p in before.player_out_id.dropna()],
            batter_runs={k: int(v) for k, v in before.groupby("batter_id").runs_batter.sum().items()},
            batter_balls={k: int(v) for k, v in before[faced].groupby("batter_id").size().items()},
            partnership_runs=part_runs,
            bowler_balls={k: int(v) for k, v in before[legal].groupby("bowler_id").size().items()},
            bowler_runs={k: int(v) for k, v in before.groupby("bowler_id").runs_total.sum().items()},
            current_bowler=None,
            last_over_bowler=last_bowler,
        )
        # Normalise to whole overs (a rain/irregular over can leave legal_balls off by a ball)
        st.legal_balls = min(st.legal_balls, 6 * over_no)
        return MatchContext(venue_id=info.venue_id, season=info.season,
                            batting_first=first, batting_second=second, state=st)

    # ------------------------------------------------------------------ lookups for new fixtures
    def latest_season(self) -> int:
        return int(self.con.execute("SELECT MAX(season) FROM dim_match").fetchone()[0])

    def teams(self, since: int | None = None) -> list[str]:
        """Teams that have played since ``since`` (default: the latest season), alphabetical."""
        since = since or self.latest_season()
        rows = self.con.execute(
            """SELECT DISTINCT t.team_name FROM innings i JOIN dim_match m USING (match_id)
               JOIN dim_team t ON t.team_id = i.batting_team_id WHERE m.season >= ? ORDER BY 1""",
            [since]).fetchall()
        return [r[0] for r in rows]

    def venues(self, since: int | None = None) -> pd.DataFrame:
        """Grounds used since ``since`` (default: three seasons back), most-used first."""
        since = since or self.latest_season() - 2
        return self.con.execute(
            """SELECT v.venue_id, v.venue_name, v.city, COUNT(*) AS matches
               FROM dim_match m JOIN dim_venue v USING (venue_id)
               WHERE m.season >= ? GROUP BY ALL ORDER BY matches DESC, v.venue_name""",
            [since]).df()

    def players(self, team: str | None = None, since: int | None = None) -> pd.DataFrame:
        """Players who appeared since ``since`` (default: previous season), optionally for one team.

        Most frequent first, so a team's regulars head the list.
        """
        since = since or self.latest_season() - 1
        return self.con.execute(
            """SELECT p.player_id, p.player_name, COUNT(*) AS matches
               FROM match_player mp JOIN dim_match m USING (match_id)
               JOIN dim_team t ON t.team_id = mp.team_id JOIN dim_player p USING (player_id)
               WHERE m.season >= ? AND (? IS NULL OR t.team_name = ?)
               GROUP BY ALL ORDER BY matches DESC, p.player_name""",
            [since, team, team]).df()

    def recent_lineup(self, team: str) -> TeamSheet:
        """Batting order and bowlers the team used in its most recent completed innings pair."""
        r = self.con.execute(
            """SELECT i.match_id, i.innings_no FROM innings i JOIN dim_match m USING (match_id)
               JOIN dim_team t ON t.team_id = i.batting_team_id
               WHERE t.team_name = ? AND i.innings_no IN (1, 2)
               ORDER BY m.match_date DESC, m.match_id DESC LIMIT 1""", [team]).fetchone()
        if r is None:
            raise KeyError(f"team {team!r} not found")
        mid, inn = int(r[0]), int(r[1])
        d = self.deliveries(mid)
        return self._sheet(mid, team, d[d.innings_no == inn], d[d.innings_no == 3 - inn])

    def actual_over(self, match_id: int, innings_no: int, over_no: int) -> dict | None:
        r = self.con.execute(
            "SELECT bowler_id, runs_conceded, wickets FROM v_over_bowler "
            "WHERE match_id=? AND innings_no=? AND over_no=?", [match_id, innings_no, over_no]).fetchone()
        if r is None:
            return None
        return {"bowler_id": r[0], "runs": int(r[1]), "wickets": int(r[2])}


def _int(x):
    return None if pd.isna(x) else int(x)
