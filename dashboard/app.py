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


def read_report(name):
    p = config.REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- layout
st.title("🏏 IPL Match Simulation & Strategy Engine")
st.caption("Neural ball-by-ball outcome model · Monte Carlo match simulation · simulated bowling strategy")

tab_live, tab_model = st.tabs(["Match centre", "Model & validation"])

with st.sidebar:
    st.header("Match")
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
