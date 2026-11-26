"""Streamlit dashboard: replay any IPL match, see live win probability, projected scores
and the bowling strategy recommendation for the next over.

Runs against the FastAPI service when IPL_API_URL is set (Docker), otherwise in-process.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipl_engine import config  # noqa: E402

API_URL = os.environ.get("IPL_API_URL")

st.set_page_config(page_title="IPL Strategy Engine", page_icon="🏏", layout="wide")


# ----------------------------------------------------------------------------- backend
class LocalBackend:
    def __init__(self):
        from ipl_engine.sim.engine import SimulationEngine
        from ipl_engine.sim.history import HistoryStore
        from ipl_engine.warehouse.ingest import connect
        self.engine = SimulationEngine()
        self.store = HistoryStore(connect())

    def matches(self, season):
        return self.store.list_matches(season)

    def simulate(self, mid, inn, ov, n):
        ctx = self.store.context_at(mid, inn, ov)
        res = self.engine.simulate(ctx, n_sims=n, seed=0)
        res["state"] = _state_summary(self.engine, ctx)
        return res

    def strategy(self, mid, inn, ov, n):
        from ipl_engine.strategy.bowling import plan_over
        ctx = self.store.context_at(mid, inn, ov)
        return plan_over(self.engine, ctx, n_sims=n, seed=0)

    def curve(self, mid, n):
        out = []
        for inn in (1, 2):
            for ov in range(20):
                if self.store.actual_over(mid, inn, ov) is None:
                    continue
                ctx = self.store.context_at(mid, inn, ov)
                r = self.engine.simulate(ctx, n_sims=n, seed=ov)
                out.append({"innings": inn, "over": ov, "runs": ctx.state.runs, "wickets": ctx.state.wickets,
                            "p_batting_first_win": r["win_prob_batting"] if inn == 1 else r["win_prob_bowling"]})
        return out

    def actual_over(self, mid, inn, ov):
        a = self.store.actual_over(mid, inn, ov)
        if a:
            a["bowler"] = self.engine.name(a["bowler_id"])
        return a

    # --- new fixtures
    def teams(self):
        return self.store.teams()

    def venues(self):
        return self.store.venues()

    def players(self, team):
        return self.store.players(team)

    def lineup(self, team):
        s = self.store.recent_lineup(team)
        return {"batting_order": [{"id": p, "name": self.engine.name(p)} for p in s.batting_order],
                "bowlers": [{"id": p, "name": self.engine.name(p)} for p in s.bowlers]}

    def simulate_custom(self, payload, n):
        from ipl_engine.sim.state import MatchContext
        ctx = MatchContext.from_dict(payload)
        res = self.engine.simulate(ctx, n_sims=n, seed=0)
        res["state"] = _state_summary(self.engine, ctx)
        return res

    def strategy_custom(self, payload, n):
        from ipl_engine.sim.state import MatchContext
        from ipl_engine.strategy.bowling import plan_over
        return plan_over(self.engine, MatchContext.from_dict(payload), n_sims=n, seed=0)


class ApiBackend:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def _post(self, path, body):
        r = requests.post(self.url + path, json=body, timeout=300)
        r.raise_for_status()
        return r.json()

    def matches(self, season):
        r = requests.get(f"{self.url}/matches", params={"season": season}, timeout=60)
        r.raise_for_status()
        return pd.DataFrame(r.json())

    def simulate(self, mid, inn, ov, n):
        return self._post("/simulate", {"match_id": mid, "innings": inn, "over": ov, "n_sims": n, "seed": 0})

    def strategy(self, mid, inn, ov, n):
        return self._post("/strategy/bowling", {"match_id": mid, "innings": inn, "over": ov, "n_sims": n, "seed": 0})

    def curve(self, mid, n):
        r = requests.get(f"{self.url}/matches/{mid}/win-probability", params={"n_sims": n}, timeout=600)
        r.raise_for_status()
        return r.json()

    def actual_over(self, mid, inn, ov):
        return None

    def _get(self, path, **params):
        r = requests.get(self.url + path, params=params, timeout=60)
        r.raise_for_status()
        return r.json()

    def teams(self):
        return self._get("/teams")

    def venues(self):
        return pd.DataFrame(self._get("/venues"))

    def players(self, team):
        return pd.DataFrame(self._get("/players", **({"team": team} if team else {})))

    def lineup(self, team):
        return self._get(f"/teams/{requests.utils.quote(team)}/lineup")

    def simulate_custom(self, payload, n):
        return self._post("/simulate", {"context": payload, "n_sims": n, "seed": 0})

    def strategy_custom(self, payload, n):
        return self._post("/strategy/bowling", {"context": payload, "n_sims": n, "seed": 0})


def _state_summary(engine, ctx):
    s = ctx.state
    return {"innings": s.innings_no, "overs": s.overs, "runs": s.runs, "wickets": s.wickets,
            "target": s.target, "batting_team": ctx.batting.team, "bowling_team": ctx.bowling.team,
            "striker": engine.name(s.striker), "non_striker": engine.name(s.non_striker)}


@st.cache_resource
def backend():
    return ApiBackend(API_URL) if API_URL else LocalBackend()


@st.cache_data(show_spinner=False)
def cached_matches(season):
    return backend().matches(season)


@st.cache_data(show_spinner=False)
def cached_sim(mid, inn, ov, n):
    return backend().simulate(mid, inn, ov, n)


@st.cache_data(show_spinner=False)
def cached_strategy(mid, inn, ov, n):
    return backend().strategy(mid, inn, ov, n)


@st.cache_data(show_spinner=False)
def cached_curve(mid, n):
    return backend().curve(mid, n)


@st.cache_data(show_spinner=False)
def cached_lookup(kind, arg=None):
    b = backend()
    return {"teams": b.teams, "venues": b.venues, "players": b.players, "lineup": b.lineup}[kind](
        *([arg] if kind in ("players", "lineup") else []))


@st.cache_data(show_spinner=False)
def cached_custom(kind, payload_json, n):
    payload = json.loads(payload_json)
    b = backend()
    return b.simulate_custom(payload, n) if kind == "sim" else b.strategy_custom(payload, n)


def read_report(name):
    p = config.REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- layout
st.title("🏏 IPL Match Simulation & Strategy Engine")
st.caption("Neural ball-by-ball outcome model · Monte Carlo match simulation · simulated bowling strategy")

tab_live, tab_new, tab_model = st.tabs(["Match centre", "Predict a new match", "Model & validation"])

with st.sidebar:
    st.header("Match centre")
    st.caption("Replay a completed match. Simulation counts below also apply to *Predict a new match*.")
    season = st.selectbox("Season", list(range(2026, 2007, -1)), index=0)
    ms = cached_matches(season)
    if ms.empty:
        st.warning("No matches for this season")
        st.stop()
    labels = {int(r.match_id): f"{str(r.match_date)[:10]} · {r.team_first} vs {r.team_second}" for r in ms.itertuples()}
    mid = st.selectbox("Fixture", list(labels)[::-1], format_func=labels.get)
    row = ms[ms.match_id == mid].iloc[0]
    innings = st.radio("Innings", [1, 2], horizontal=True)
    over = st.slider("State at start of over", 1, 20, 1 if innings == 1 else 1) - 1
    n_sims = st.select_slider("Simulations per query", [2000, 5000, 10000, 20000], value=10000)
    n_strat = st.select_slider("Simulations per bowling option", [500, 1000, 2000, 5000], value=2000)
    st.caption("Backend: " + (f"API {API_URL}" if API_URL else "in-process engine"))

with tab_live:
    st.subheader(f"{row.team_first} vs {row.team_second}")
    st.caption(f"{row.venue} · {str(row.match_date)[:10]} · Result: "
               f"{row.winner or row.result} ({row.team_first} {row.first_total:.0f}, {row.team_second} {row.second_total:.0f})")

    with st.spinner(f"Running {n_sims:,} match simulations…"):
        res = cached_sim(int(mid), innings, over, n_sims)
    s = res["state"]
    def kpi(col, label, value, sub):
        col.metric(label, value)
        col.caption(sub)

    ci_pct = int(res["ci_level"] * 100)
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, s["batting_team"], f"{s['runs']}/{s['wickets']}", f"after {s['overs']} overs")
    kpi(c2, f"Win prob · {s['batting_team']}", f"{res['win_prob_batting']:.1%}",
        f"±{(res['win_prob_ci95'][1] - res['win_prob_ci95'][0]) / 2:.1%} (95% CI)")
    fi, si = res["first_innings"], res["second_innings"]
    if innings == 1:
        kpi(c3, f"Projected {fi['team']} total", f"{fi['projected_mean']:.0f}",
            f"{ci_pct}% CI {fi['interval'][0]:.0f}–{fi['interval'][1]:.0f}")
    else:
        balls_left = 120 - int(s["overs"].split(".")[0]) * 6 - int(s["overs"].split(".")[1])
        kpi(c3, "Target", f"{s['target']}", f"need {s['target'] - s['runs']} off {balls_left} balls")
    kpi(c4, f"Projected {si['team']} score", f"{si['projected_mean']:.0f}",
        f"{ci_pct}% CI {si['interval'][0]:.0f}–{si['interval'][1]:.0f}")
    st.caption(f"At the crease: {s['striker']} & {s['non_striker']} · {res['n_sims']:,} sims in {res['latency_ms']:.0f} ms")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Simulated final score — current innings**")
        hist = res["score_histogram"]
        fig = go.Figure(go.Bar(x=list(range(len(hist))), y=hist, marker_color="#3b82f6"))
        lo, hi = (fi if innings == 1 else si)["interval"]
        fig.add_vrect(x0=lo, x1=hi, fillcolor="#3b82f6", opacity=0.08, line_width=0)
        if innings == 2:
            fig.add_vline(x=s["target"] - 0.5, line_dash="dash", line_color="#ef4444", annotation_text="target")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="runs", yaxis_title="sims",
                          xaxis_range=[max(0, lo - 40), hi + 40])
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown(f"**Bowling options for over {over + 1}** ({s['bowling_team']})")
        try:
            with st.spinner("Simulating each bowling option…"):
                strat = cached_strategy(int(mid), innings, over, n_strat)
            df = pd.DataFrame(strat["options"])[["rank", "bowler", "overs_bowled", "win_prob_bowling",
                                                  "win_prob_delta_vs_best", "exp_runs_over", "wicket_prob_over"]]
            df.columns = ["Rank", "Bowler", "Overs so far", "Win prob", "Δ vs best", "Exp. runs", "Wicket %"]
            st.dataframe(df.style.format({"Win prob": "{:.1%}", "Δ vs best": "{:+.1%}", "Exp. runs": "{:.1f}",
                                          "Wicket %": "{:.0%}", "Overs so far": "{:.0f}"}),
                         hide_index=True, use_container_width=True)
            st.info(strat["recommendation"])
            actual = backend().actual_over(int(mid), innings, over)
            if actual:
                st.caption(f"Actually bowled: **{actual['bowler']}** — {actual['runs']} runs, {actual['wickets']} wkt")
        except Exception as e:  # noqa: BLE001
            st.warning(f"No strategy available at this point: {e}")

    st.markdown("**Win-probability worm**")
    if st.button("Compute over-by-over win probability (2,000 sims per over)"):
        with st.spinner("Simulating every over of the match…"):
            curve = pd.DataFrame(cached_curve(int(mid), 2000))
        curve["x"] = curve.over + (curve.innings - 1) * 20
        fig = go.Figure(go.Scatter(x=curve.x, y=curve.p_batting_first_win, mode="lines+markers",
                                   line=dict(color="#3b82f6"), name=row.team_first))
        fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
        fig.add_vline(x=20, line_dash="dash", line_color="gray", annotation_text="innings break")
        fig.update_layout(height=340, yaxis_range=[0, 1], yaxis_tickformat=".0%",
                          xaxis_title="overs (innings 1 → innings 2)",
                          yaxis_title=f"P({row.team_first} win)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

def _team_picker(side: str, team: str, names: dict, all_ids: list) -> tuple[list, list]:
    """Batting order + bowlers for one team, pre-filled with the XI from its latest match."""
    lu = cached_lookup("lineup", team)
    for p in lu["batting_order"] + lu["bowlers"]:
        names.setdefault(p["id"], p["name"])
    regulars = list(cached_lookup("players", team).player_id)
    default_bat = [p["id"] for p in lu["batting_order"]]
    default_bowl = [p["id"] for p in lu["bowlers"]]
    options = list(dict.fromkeys(default_bat + default_bowl + regulars + all_ids))
    st.markdown(f"**{team}**")
    bat = st.multiselect("Batting order (top to bottom)", options, default=default_bat, max_selections=11,
                         format_func=lambda p: names.get(p, p), key=f"bat_{side}_{team}")
    bowl = st.multiselect("Bowlers available", options, default=default_bowl,
                          format_func=lambda p: names.get(p, p), key=f"bowl_{side}_{team}")
    return bat, bowl


with tab_new:
    st.subheader("Predict a new match")
    st.caption("Set up any fixture: tomorrow's game, or one you're watching live. Each team's XI is pre-filled from "
               "its most recent match; edit it to match the real team sheet. The engine then simulates the rest of the match.")
    try:
        team_list = cached_lookup("teams")
        venue_df = cached_lookup("venues")
        all_players = cached_lookup("players", None)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load teams and players from the warehouse: {e}")
        st.stop()
    names = dict(zip(all_players.player_id, all_players.player_name))
    all_ids = list(all_players.player_id)

    c1, c2, c3, c4 = st.columns([3, 3, 4, 1.4])
    t1 = c1.selectbox("Team batting first", team_list, index=0, key="new_t1")
    t2 = c2.selectbox("Team batting second", [t for t in team_list if t != t1], index=0, key="new_t2")
    venue_labels = {int(r.venue_id): f"{r.venue_name}, {r.city}" if isinstance(r.city, str) else r.venue_name
                    for r in venue_df.itertuples()}
    venue_id = c3.selectbox("Venue", list(venue_labels), format_func=venue_labels.get, key="new_venue")
    new_season = c4.number_input("Season", 2008, 2035, config.TEST_SEASONS[1], key="new_season")

    with st.expander("Playing XIs and bowlers", expanded=False):
        a, b = st.columns(2)
        with a:
            bat1, bowl1 = _team_picker("first", t1, names, all_ids)
        with b:
            bat2, bowl2 = _team_picker("second", t2, names, all_ids)

    mode = st.radio("Situation", ["Before the match", "Live: match in progress"], horizontal=True, key="new_mode")
    nm = lambda p: names.get(p, p)  # noqa: E731
    state = {"innings_no": 1}
    balls_in_over = 0
    problems = []
    if mode.startswith("Live"):
        inn_new = st.radio("Innings in progress", [1, 2], horizontal=True, key="new_inn",
                           format_func=lambda i: f"1st innings · {t1} batting" if i == 1 else f"2nd innings · {t2} chasing")
        bat_order = bat1 if inn_new == 1 else bat2
        bowl_order = bowl2 if inn_new == 1 else bowl1
        l1, l2, l3, l4, l5 = st.columns(5)
        runs_now = l1.number_input("Runs", 0, 400, 0, key="new_runs")
        wkts_now = l2.number_input("Wickets", 0, 9, 0, key="new_wkts")
        overs_done = l3.number_input("Overs completed", 0, 19, 0, key="new_overs")
        balls_in_over = l4.number_input("Balls into current over", 0, 5, 0, key="new_balls")
        target = l5.number_input("Target", 1, 400, 180, key="new_target", disabled=inn_new == 1)

        not_out = list(bat_order)
        s1, s2, s3 = st.columns(3)
        striker = s1.selectbox("Striker", not_out, index=min(wkts_now, max(len(not_out) - 1, 0)),
                               format_func=nm, key=f"new_striker_{inn_new}_{wkts_now}") if not_out else None
        rest = [p for p in not_out if p != striker]
        non_striker = s2.selectbox("Non-striker", rest, index=min(wkts_now, max(len(rest) - 1, 0)),
                                   format_func=nm, key=f"new_nonstriker_{inn_new}_{wkts_now}_{striker}") if rest else None
        auto_out = [p for p in bat_order if p not in (striker, non_striker)][:wkts_now]
        dismissed = s3.multiselect("Already out", [p for p in bat_order if p not in (striker, non_striker)],
                                   default=auto_out, format_func=nm, key=f"new_out_{wkts_now}_{striker}_{non_striker}")
        if len(dismissed) != wkts_now:
            problems.append(f"'Already out' lists {len(dismissed)} batters but wickets is {wkts_now}.")

        with st.expander("Bowling figures so far and other details", expanded=overs_done > 0):
            fig_df = pd.DataFrame({"Bowler": [nm(p) for p in bowl_order], "Overs": [0] * len(bowl_order),
                                   "Runs conceded": [0] * len(bowl_order)})
            fig_df = st.data_editor(fig_df, hide_index=True, disabled=["Bowler"], use_container_width=True,
                                    column_config={"Overs": st.column_config.NumberColumn(min_value=0, max_value=4, step=1),
                                                   "Runs conceded": st.column_config.NumberColumn(min_value=0, step=1)},
                                    key=f"new_figs_{inn_new}_{'-'.join(bowl_order)}")
            d1, d2 = st.columns(2)
            last_bowler = d1.selectbox("Bowled the previous over", [None] + bowl_order,
                                       format_func=lambda p: "—" if p is None else nm(p), key="new_last")
            cur_bowler = d2.selectbox("Bowling the current over", [None] + bowl_order, disabled=balls_in_over == 0,
                                      format_func=lambda p: "—" if p is None else nm(p), key="new_cur")
            e1, e2, e3, e4, e5 = st.columns(5)
            sr = e1.number_input("Striker runs", 0, 200, 0, key="new_sr")
            sb = e2.number_input("Striker balls", 0, 120, 0, key="new_sb")
            nr = e3.number_input("Non-striker runs", 0, 200, 0, key="new_nr")
            nb = e4.number_input("Non-striker balls", 0, 120, 0, key="new_nb")
            pr = e5.number_input("Partnership runs", 0, 300, 0, key="new_pr")

        overs_by = dict(zip(bowl_order, fig_df["Overs"].fillna(0).astype(int)))
        runs_by = dict(zip(bowl_order, fig_df["Runs conceded"].fillna(0).astype(int)))
        bowler_balls = {p: o * 6 for p, o in overs_by.items() if o}
        if balls_in_over and cur_bowler:
            bowler_balls[cur_bowler] = bowler_balls.get(cur_bowler, 0) + int(balls_in_over)
        if sum(overs_by.values()) not in (0, overs_done):
            problems.append(f"Bowling figures add up to {sum(overs_by.values())} overs but {overs_done} are completed.")
        if balls_in_over and not cur_bowler:
            problems.append("Pick who is bowling the current over.")
        if overs_done and not last_bowler and not balls_in_over:
            problems.append("Pick who bowled the previous over (they can't bowl the next one).")
        if inn_new == 2 and runs_now >= target:
            problems.append("Runs already reach the target.")
        state = {
            "innings_no": int(inn_new), "runs": int(runs_now), "wickets": int(wkts_now),
            "legal_balls": int(overs_done * 6 + balls_in_over), "target": int(target) if inn_new == 2 else None,
            "striker": striker, "non_striker": non_striker, "dismissed": list(dismissed),
            "batter_runs": {k: int(v) for k, v in ((striker, sr), (non_striker, nr)) if k and v},
            "batter_balls": {k: int(v) for k, v in ((striker, sb), (non_striker, nb)) if k and v},
            "partnership_runs": int(pr), "bowler_balls": bowler_balls,
            "bowler_runs": {p: r for p, r in runs_by.items() if r},
            "current_bowler": cur_bowler if balls_in_over else None,
            "last_over_bowler": last_bowler if overs_done else None,
        }

    if len(bat1) < 2 or len(bat2) < 2:
        problems.append("Each batting order needs at least two players.")
    if len(bowl1) < 5 or len(bowl2) < 5:
        problems.append("Pick at least five bowlers per team (each may bowl only four overs).")

    payload = {"venue_id": int(venue_id), "season": int(new_season),
               "batting_first": {"team": t1, "batting_order": bat1, "bowlers": bowl1},
               "batting_second": {"team": t2, "batting_order": bat2, "bowlers": bowl2},
               "state": state}
    payload_json = json.dumps(payload, sort_keys=True)

    for p in problems:
        st.warning(p)
    if st.button("Run prediction", type="primary", disabled=bool(problems), key="new_run"):
        st.session_state["new_payload"] = payload_json
    if st.session_state.get("new_payload") not in (None, payload_json):
        st.info("Inputs changed: press **Run prediction** to update.")

    if st.session_state.get("new_payload") == payload_json:
        try:
            with st.spinner(f"Running {n_sims:,} match simulations…"):
                res = cached_custom("sim", payload_json, n_sims)
        except Exception as e:  # noqa: BLE001
            st.error(f"Simulation failed: {e}")
            st.stop()
        s_new, fi, si = res["state"], res["first_innings"], res["second_innings"]
        inn_now = int(s_new["innings"])
        p_t1 = res["win_prob_batting"] if inn_now == 1 else res["win_prob_bowling"]
        ci_pct = int(res["ci_level"] * 100)
        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, f"Win prob · {t1}", f"{p_t1:.1%}", "batting first")
        kpi(k2, f"Win prob · {t2}", f"{1 - p_t1:.1%}", "batting second")
        if inn_now == 1:
            kpi(k3, f"Projected {t1} total", f"{fi['projected_mean']:.0f}",
                f"{ci_pct}% range {fi['interval'][0]:.0f}–{fi['interval'][1]:.0f}")
        else:
            left_balls = 120 - payload["state"]["legal_balls"]
            kpi(k3, "Target", f"{s_new['target']}", f"need {s_new['target'] - s_new['runs']} off {left_balls} balls")
        kpi(k4, f"Projected {t2} score", f"{si['projected_mean']:.0f}",
            f"{ci_pct}% range {si['interval'][0]:.0f}–{si['interval'][1]:.0f}")
        st.caption(f"{s_new['batting_team']} {s_new['runs']}/{s_new['wickets']} after {s_new['overs']} overs · "
                   f"{res['n_sims']:,} sims in {res['latency_ms']:.0f} ms")
        if abs(p_t1 - 0.5) < 0.08:
            st.caption("Close to 50/50. Before a ball is bowled T20 matches are hard to call; "
                       "predictions sharpen as the match goes on.")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Simulated final score: current innings**")
            hist = res["score_histogram"]
            fig = go.Figure(go.Bar(x=list(range(len(hist))), y=hist, marker_color="#3b82f6"))
            lo, hi = (fi if inn_now == 1 else si)["interval"]
            fig.add_vrect(x0=lo, x1=hi, fillcolor="#3b82f6", opacity=0.08, line_width=0)
            if inn_now == 2:
                fig.add_vline(x=s_new["target"] - 0.5, line_dash="dash", line_color="#ef4444", annotation_text="target")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="runs", yaxis_title="sims",
                              xaxis_range=[max(0, lo - 40), hi + 40])
            st.plotly_chart(fig, use_container_width=True)
        with g2:
            next_over = payload["state"].get("legal_balls", 0) // 6 + 1
            st.markdown(f"**Bowling options for over {next_over}** ({s_new['bowling_team']})")
            if balls_in_over:
                st.caption("Bowling options are ranked at the start of an over. Set *Balls into current over* to 0 "
                           "(and move to the next over) to see them.")
            else:
                try:
                    with st.spinner("Simulating each bowling option…"):
                        strat = cached_custom("strategy", payload_json, n_strat)
                    df = pd.DataFrame(strat["options"])[["rank", "bowler", "overs_bowled", "win_prob_bowling",
                                                          "win_prob_delta_vs_best", "exp_runs_over", "wicket_prob_over"]]
                    df.columns = ["Rank", "Bowler", "Overs so far", "Win prob", "Δ vs best", "Exp. runs", "Wicket %"]
                    st.dataframe(df.style.format({"Win prob": "{:.1%}", "Δ vs best": "{:+.1%}", "Exp. runs": "{:.1f}",
                                                  "Wicket %": "{:.0%}", "Overs so far": "{:.0f}"}),
                                 hide_index=True, use_container_width=True)
                    st.info(strat["recommendation"])
                except Exception as e:  # noqa: BLE001
                    st.warning(f"No strategy available at this point: {e}")

with tab_model:
    m = read_report("../artifacts/model_metrics.json") or {}
    sim = read_report("simulation_eval.json")
    bt = read_report("strategy_backtest.json")
    if m:
        st.subheader("Delivery outcome model (8 classes, held-out 2025–2026)")
        a, b, c, d = st.columns(4)
        a.metric("Test log loss", f"{m['test_log_loss']:.3f}")
        b.metric("Frequency baseline", f"{m['test_log_loss_baseline_frequency']:.3f}")
        c.metric("Phase/wicket baseline", f"{m['test_log_loss_baseline_context']:.3f}")
        d.metric("Temperature", f"{m['temperature']:.3f}")
        st.caption(f"Classwise ECE {m['test_ece_uncalibrated']:.4f} → {m['test_ece_calibrated']:.4f} after temperature scaling")
    if sim:
        st.subheader("Monte Carlo engine")
        a, b, c = st.columns(3)
        a.metric("Win-prob Brier (all checkpoints)", f"{sim['overall_brier']:.3f}")
        b.metric(f"{int(sim['ci_level']*100)}% interval coverage", f"{sim['first_innings_interval_coverage']:.1%}")
        c.metric("10K full-match sims", f"{sim['benchmark']['full_match_seconds_median']:.2f}s")
        rel = pd.DataFrame(sim["reliability"])
        fig = go.Figure([go.Scatter(x=rel.mean_pred, y=rel.observed, mode="markers+lines", name="engine"),
                         go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="gray"), name="perfect")])
        fig.update_layout(height=320, xaxis_title="predicted win prob", yaxis_title="observed win rate",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    if bt:
        st.subheader("Bowling strategy backtest")
        a, b, c = st.columns(3)
        a.metric("Historical decisions", f"{bt['n_decisions']:,}")
        b.metric("Agreement with captain (top-1)", f"{bt['top1_agreement']:.1%}", f"random {bt['top1_random_baseline']:.1%}",
                 delta_color="off")
        c.metric("Pred vs actual runs (chosen bowler)", f"{bt['mean_pred_runs_chosen']:.2f} / {bt['mean_actual_runs_chosen']:.2f}")
    if not (m or sim or bt):
        st.info("Run `make train evaluate backtest` to populate this page.")
