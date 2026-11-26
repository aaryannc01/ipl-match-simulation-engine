"""Vectorised Monte Carlo match engine.

Every simulation advances ball by ball. At each step the neural network is evaluated once
for *all* still-active simulations (a single batched forward pass), an outcome is sampled
per simulation, and the match state (score, wickets, strike, batter and bowler figures,
bowler quotas) is updated with NumPy array ops. Thousands of full matches therefore cost
roughly ~250 batched forward passes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ipl_engine import config
from ipl_engine.model.features import numeric_features
from ipl_engine.model.net import DeliveryNet
from ipl_engine.sim.state import InningsState, MatchContext, TeamSheet

CLASS_RUNS = np.array(config.CLASS_RUNS, dtype=np.int64)
MAX_SLOTS = 12
MIN_BOWLERS = 5


@dataclass
class InningsResult:
    runs: np.ndarray
    wickets: np.ndarray
    balls: np.ndarray
    over_runs: np.ndarray | None = None       # runs in the first simulated over (strategy)
    over_wickets: np.ndarray | None = None


class _Uniforms:
    """Random stream with optional common random numbers across K replicated blocks."""

    def __init__(self, rng: np.random.Generator, n_total: int, reps: int) -> None:
        self.rng, self.n, self.reps = rng, n_total, reps
        self.base = n_total // reps

    def draw(self) -> np.ndarray:
        u = self.rng.random(self.base)
        return np.tile(u, self.reps) if self.reps > 1 else u


class SimulationEngine:
    def __init__(self, artifact_dir: str | Path | None = None, threads: int | None = None) -> None:
        artifact_dir = Path(artifact_dir or config.ARTIFACT_DIR)
        self.meta = json.loads((artifact_dir / "meta.json").read_text())
        self.model = DeliveryNet.from_checkpoint(artifact_dir / "model.pt")
        if threads:
            torch.set_num_threads(threads)
        self.batter_vocab: dict = self.meta["batter_vocab"]
        self.bowler_vocab: dict = self.meta["bowler_vocab"]
        self.venue_vocab: dict = self.meta["venue_vocab"]
        self.usage: dict = self.meta["bowler_phase_usage"]
        self.names: dict = self.meta["player_names"]
        self.extra_cdf = np.cumsum(self.meta["extra_runs_dist"])

    # ------------------------------------------------------------------ helpers
    def name(self, pid: str | None) -> str:
        return self.names.get(pid, pid or "Unknown")

    def _bowler_pool(self, bowl: TeamSheet, st: InningsState) -> list[str | None]:
        pool: list[str | None] = []
        for p in list(bowl.bowlers) + list(st.bowler_balls) + [st.current_bowler, st.last_over_bowler]:
            if p is not None and p not in pool:
                pool.append(p)
        while len(pool) < MIN_BOWLERS:     # pad with anonymous part-timers so quotas stay feasible
            pool.append(None)
        return pool

    def eligible_bowlers(self, ctx: MatchContext) -> list[str]:
        """Bowlers allowed to bowl the next over (quota and no consecutive overs)."""
        st = ctx.state
        pool = self._bowler_pool(ctx.bowling, st)
        return [p for p in pool if p is not None
                and st.bowler_balls.get(p, 0) < 6 * config.MAX_OVERS_PER_BOWLER
                and p != st.last_over_bowler]

    @torch.inference_mode()
    def _probs(self, batter, bowler, venue, numeric) -> np.ndarray:
        logits = self.model.fast_forward(torch.from_numpy(batter), torch.from_numpy(bowler),
                            torch.from_numpy(venue), torch.from_numpy(numeric))
        return torch.softmax(logits, dim=-1).numpy()

    # ------------------------------------------------------------------ innings
    def _run_innings(
        self,
        n: int,
        innings_no: int,
        bat: TeamSheet,
        bowl: TeamSheet,
        st: InningsState | None,
        target: np.ndarray | None,
        venue_idx: int,
        season: int,
        uni: _Uniforms,
        forced: np.ndarray | None = None,
    ) -> InningsResult:
        st = st or InningsState(innings_no=innings_no)
        dismissed = set(st.dismissed)

        # ---- batting slots: [striker, non-striker, next batters...]
        order = [p for p in bat.batting_order if p not in dismissed]
        striker = st.striker or (order[0] if order else None)
        non_striker = st.non_striker or next((p for p in order if p != striker), None)
        queue = [p for p in order if p not in (striker, non_striker)]
        slots = [striker, non_striker] + queue
        slots = (slots + [None] * MAX_SLOTS)[:MAX_SLOTS]
        slot_vocab = np.array([self.batter_vocab.get(p, 0) if p else 0 for p in slots], dtype=np.int64)

        bat_runs = np.tile(np.array([st.batter_runs.get(p, 0) if p else 0 for p in slots]), (n, 1))
        bat_balls = np.tile(np.array([st.batter_balls.get(p, 0) if p else 0 for p in slots]), (n, 1))
        s_idx = np.zeros(n, dtype=np.int64)
        ns_idx = np.ones(n, dtype=np.int64)
        nxt = np.full(n, 2, dtype=np.int64)

        # ---- bowling pool
        pool = self._bowler_pool(bowl, st)
        b = len(pool)
        pool_vocab = np.array([self.bowler_vocab.get(p, 0) if p else 0 for p in pool], dtype=np.int64)
        usage = np.array([self.usage.get(p, [1 / 3] * 3) if p else [0.05] * 3 for p in pool])  # [B,3]
        bowl_balls = np.tile(np.array([st.bowler_balls.get(p, 0) if p else 0 for p in pool]), (n, 1))
        bowl_runs = np.tile(np.array([st.bowler_runs.get(p, 0) if p else 0 for p in pool]), (n, 1))
        mid_over = st.legal_balls % 6 != 0 and st.current_bowler in pool
        cur = np.full(n, pool.index(st.current_bowler) if mid_over else -1, dtype=np.int64)
        last = np.full(n, pool.index(st.last_over_bowler) if st.last_over_bowler in pool else -1,
                       dtype=np.int64)
        need_bowler = np.full(n, not mid_over)

        runs = np.full(n, st.runs, dtype=np.int64)
        wkts = np.full(n, st.wickets, dtype=np.int64)
        balls = np.full(n, st.legal_balls, dtype=np.int64)
        part = np.full(n, st.partnership_runs, dtype=np.int64)
        inn_arr = np.full(n, innings_no)
        season_arr = np.full(n, season)
        venue_arr = np.full(n, venue_idx, dtype=np.int64)
        tgt = target if target is not None else np.zeros(n, dtype=np.int64)

        start_balls, start_runs, start_wk = st.legal_balls, st.runs, st.wickets
        over_runs = np.full(n, -1, dtype=np.int64)
        over_wk = np.full(n, -1, dtype=np.int64)

        def is_done():
            d = (balls >= config.MAX_BALLS) | (wkts >= 10)
            if target is not None:
                d |= runs >= tgt
            return d

        done = is_done()
        rows = np.arange(n)
        for _ in range(400):
            if done.all():
                break
            u_cls, u_extra, u_bowl = uni.draw(), uni.draw(), uni.draw()
            a = np.flatnonzero(~done)

            # -- choose a bowler at the start of each over
            nb = a[need_bowler[a]]
            if nb.size:
                if forced is not None:
                    f = nb[(balls[nb] == start_balls) & (forced[nb] >= 0)]
                    cur[f] = forced[f]
                    nb = np.setdiff1d(nb, f, assume_unique=True)
                if nb.size:
                    phase = np.select([balls[nb] < 36, balls[nb] < 90], [0, 1], 2)
                    remaining = np.maximum(6 * config.MAX_OVERS_PER_BOWLER - bowl_balls[nb], 0)
                    elig = (remaining > 0) & (np.arange(b)[None, :] != last[nb][:, None])
                    none = ~elig.any(1)
                    elig[none] = np.arange(b)[None, :] != last[nb[none]][:, None]
                    w = usage[:, phase].T * (remaining + 1) * elig
                    cdf = np.cumsum(w, axis=1)
                    pick = (cdf < (u_bowl[nb] * cdf[:, -1])[:, None]).sum(1)
                    cur[nb] = np.minimum(pick, b - 1)
                need_bowler[a] = False

            # -- one batched forward pass for every active simulation
            sa, ca = s_idx[a], cur[a]
            x = numeric_features(
                innings_no=inn_arr[a], legal_balls=balls[a], wickets=wkts[a], runs=runs[a],
                target=tgt[a], batter_balls=bat_balls[a, sa], batter_runs=bat_runs[a, sa],
                partnership=part[a], bowler_balls=bowl_balls[a, ca], bowler_runs=bowl_runs[a, ca],
                season=season_arr[a],
            )
            p = self._probs(slot_vocab[sa], pool_vocab[ca], venue_arr[a], x)
            cls = np.minimum((np.cumsum(p, axis=1) < u_cls[a][:, None]).sum(1), config.N_CLASSES - 1)

            # -- apply outcome
            legal = cls != config.EXTRA_CLASS
            extra_runs = np.searchsorted(self.extra_cdf, u_extra[a], side="right")
            r = np.where(legal, CLASS_RUNS[cls], np.minimum(extra_runs, 7))
            is_w = cls == config.WICKET_CLASS
            runs[a] += r
            part[a] += r
            bowl_runs[a, ca] += r
            bowl_balls[a, ca] += legal
            bat_runs[a, sa] += np.where(legal, r, 0)
            bat_balls[a, sa] += legal
            balls[a] += legal
            wkts[a] += is_w

            wa = a[is_w]
            s_idx[wa] = np.minimum(nxt[wa], MAX_SLOTS - 1)
            nxt[wa] += 1
            part[wa] = 0

            over_end = legal & (balls[a] % 6 == 0)
            swap = (legal & ~is_w & (r % 2 == 1)) ^ over_end
            sw = a[swap]
            s_idx[sw], ns_idx[sw] = ns_idx[sw], s_idx[sw].copy()
            oe = a[over_end]
            last[oe] = cur[oe]
            need_bowler[oe] = True

            if forced is not None:
                rec = a[(balls[a] == start_balls + 6) & (over_runs[a] < 0)]
                over_runs[rec] = runs[rec] - start_runs
                over_wk[rec] = wkts[rec] - start_wk

            done = is_done()

        if forced is not None:
            miss = over_runs < 0
            over_runs[miss] = runs[miss] - start_runs
            over_wk[miss] = wkts[miss] - start_wk
        del rows
        return InningsResult(runs, wkts, balls,
                             over_runs if forced is not None else None,
                             over_wk if forced is not None else None)

    # ------------------------------------------------------------------ match
    def _simulate_raw(self, ctx: MatchContext, n: int, seed: int | None,
                      forced: np.ndarray | None = None, reps: int = 1):
        rng = np.random.default_rng(seed)
        uni = _Uniforms(rng, n, reps)
        venue_idx = self.venue_vocab.get(str(ctx.venue_id), 0)
        st = ctx.state
        if st.innings_no == 1:
            r1 = self._run_innings(n, 1, ctx.batting_first, ctx.batting_second, st, None,
                                   venue_idx, ctx.season, uni, forced)
            target = r1.runs + 1
            r2 = self._run_innings(n, 2, ctx.batting_second, ctx.batting_first, None, target,
                                   venue_idx, ctx.season, uni)
            first_total, current = r1.runs, r1
        else:
            target = np.full(n, int(st.target))
            r2 = self._run_innings(n, 2, ctx.batting_second, ctx.batting_first, st, target,
                                   venue_idx, ctx.season, uni, forced)
            first_total, current, r1 = target - 1, r2, None
        first_wins = (first_total > r2.runs).astype(float) + 0.5 * (first_total == r2.runs)
        return first_total, r1, r2, first_wins, current

    @staticmethod
    def _interval(x: np.ndarray, level: float) -> list[float]:
        lo = (1 - level) / 2 * 100
        return [float(np.percentile(x, lo)), float(np.percentile(x, 100 - lo))]

    def simulate(self, ctx: MatchContext, n_sims: int = 10_000, seed: int | None = None,
                 ci_level: float = 0.90) -> dict:
        """Estimate win probability and projected scores from the current state."""
        t0 = time.perf_counter()
        first_total, r1, r2, first_wins, _ = self._simulate_raw(ctx, n_sims, seed)
        p_first = float(first_wins.mean())
        se = float(first_wins.std(ddof=1) / np.sqrt(n_sims))
        batting_first_now = ctx.state.innings_no == 1
        p_bat = p_first if batting_first_now else 1 - p_first
        out = {
            "n_sims": n_sims,
            "ci_level": ci_level,
            "batting_team": ctx.batting.team,
            "bowling_team": ctx.bowling.team,
            "win_prob_batting": p_bat,
            "win_prob_bowling": 1 - p_bat,
            "win_prob_ci95": [max(0.0, p_bat - 1.96 * se), min(1.0, p_bat + 1.96 * se)],
            "first_innings": {
                "team": ctx.batting_first.team,
                "projected_mean": float(first_total.mean()),
                "projected_median": float(np.median(first_total)),
                "interval": self._interval(first_total, ci_level),
            },
            "second_innings": {
                "team": ctx.batting_second.team,
                "projected_mean": float(r2.runs.mean()),
                "interval": self._interval(r2.runs, ci_level),
                "chase_success_prob": float((r2.runs > first_total).mean()),
                "tie_prob": float((r2.runs == first_total).mean()),
            },
            "score_histogram": np.bincount(
                np.clip(r1.runs if r1 is not None else r2.runs, 0, 300)).tolist(),
        }
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def rank_bowlers(self, ctx: MatchContext, n_sims: int = 2000, seed: int | None = None,
                     candidates: list[str] | None = None) -> dict:
        """Simulate the rest of the match once per candidate bowler for the next over and rank
        them by the bowling side's resulting win probability (common random numbers)."""
        st = ctx.state
        if st.legal_balls % 6 != 0:
            raise ValueError("Bowling options can only be ranked at the start of an over")
        t0 = time.perf_counter()
        cands = candidates or self.eligible_bowlers(ctx)
        if not cands:
            raise ValueError("No eligible bowlers for the next over")
        pool = self._bowler_pool(ctx.bowling, st)
        k = len(cands)
        forced = np.repeat(np.array([pool.index(c) for c in cands]), n_sims)
        first_total, _, r2, first_wins, cur = self._simulate_raw(ctx, n_sims * k, seed, forced, reps=k)
        bowl_wins = first_wins if st.innings_no == 2 else 1 - first_wins
        rows = []
        for i, c in enumerate(cands):
            sl = slice(i * n_sims, (i + 1) * n_sims)
            rows.append({
                "bowler_id": c,
                "bowler": self.name(c),
                "overs_bowled": st.bowler_balls.get(c, 0) / 6,
                "win_prob_bowling": float(bowl_wins[sl].mean()),
                "exp_runs_over": float(cur.over_runs[sl].mean()),
                "wicket_prob_over": float((cur.over_wickets[sl] > 0).mean()),
            })
        rows.sort(key=lambda r: -r["win_prob_bowling"])
        best = rows[0]["win_prob_bowling"]
        for rank, r in enumerate(rows, 1):
            r["rank"] = rank
            r["win_prob_delta_vs_best"] = r["win_prob_bowling"] - best
        return {"over": st.legal_balls // 6 + 1, "innings": st.innings_no,
                "bowling_team": ctx.bowling.team, "n_sims_per_option": n_sims,
                "options": rows, "latency_ms": (time.perf_counter() - t0) * 1000}
