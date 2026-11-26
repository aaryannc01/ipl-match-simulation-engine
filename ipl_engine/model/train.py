"""Train the delivery-outcome network, calibrate it and log everything to MLflow.

Temporal split: train 2008-2023, validation 2024 (early stopping + temperature fit),
test 2025-2026 (held out, reported once).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import mlflow
import numpy as np
import torch
import torch.nn.functional as F

from ipl_engine import config
from ipl_engine.model.calibration import expected_calibration_error, fit_temperature, log_loss
from ipl_engine.model.data import (
    Encoded,
    bowler_phase_usage,
    build_vocab,
    encode,
    extra_runs_distribution,
    load_deliveries,
    split_mask,
)
from ipl_engine.model.features import N_NUMERIC, NUMERIC_FEATURES
from ipl_engine.model.net import DeliveryNet
from ipl_engine.warehouse.ingest import connect

DEFAULT_GRID = {
    "emb_dim": [8, 16],
    "hidden": [(64, 32), (128, 64)],
    "dropout": [0.1],
    "lr": [2e-3],
    "weight_decay": [1e-4],
}


def to_tensors(e: Encoded):
    return (torch.from_numpy(e.batter), torch.from_numpy(e.bowler), torch.from_numpy(e.venue),
            torch.from_numpy(e.numeric), torch.from_numpy(e.y))


@torch.no_grad()
def predict_logits(model: DeliveryNet, tensors, batch: int = 65536, raw: bool = True) -> torch.Tensor:
    model.eval()
    b, w, v, x, _ = tensors
    out = []
    for i in range(0, len(b), batch):
        sl = slice(i, i + batch)
        fn = model.logits if raw else model.forward
        out.append(fn(b[sl], w[sl], v[sl], x[sl]))
    return torch.cat(out)


def train_one(params: dict, vocab_sizes, train_t, val_t, max_epochs: int, batch: int, seed: int):
    torch.manual_seed(seed)
    model = DeliveryNet(*vocab_sizes, n_numeric=N_NUMERIC, batter_dim=params["emb_dim"],
                        bowler_dim=params["emb_dim"], venue_dim=4,
                        hidden=params["hidden"], dropout=params["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    n = len(train_t[0])
    best, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            b, w, v, x, y = (t[idx] for t in train_t)
            loss = F.cross_entropy(model.logits(b, w, v, x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_loss = F.cross_entropy(predict_logits(model, val_t), val_t[4]).item()
        history.append((total / n, val_loss))
        mlflow.log_metrics({"train_loss": total / n, "val_loss": val_loss}, step=epoch)
        if val_loss < best - 1e-5:
            best, patience = val_loss, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 3:
                break
    model.load_state_dict(best_state)
    return model, best, history


def frequency_baseline(train_y: np.ndarray, n: int) -> np.ndarray:
    freq = np.bincount(train_y, minlength=config.N_CLASSES) / len(train_y)
    return np.tile(freq, (n, 1))


def context_baseline(train_df, eval_df) -> np.ndarray:
    """Empirical outcome distribution per (innings, phase, wicket bucket) — a stronger baseline."""
    def key(df):
        wb = np.minimum(df["wickets_before"].to_numpy() // 3, 3)
        return df["innings_no"].astype(str) + "_" + df["phase"] + "_" + wb.astype(str)

    k_train, k_eval = key(train_df), key(eval_df)
    table = {}
    for k, grp in train_df.groupby(k_train.to_numpy())["outcome"]:
        cnt = np.bincount(grp.to_numpy(), minlength=config.N_CLASSES) + 1.0
        table[k] = cnt / cnt.sum()
    fallback = np.bincount(train_df["outcome"], minlength=config.N_CLASSES) / len(train_df)
    return np.stack([table.get(k, fallback) for k in k_eval])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--min-count", type=int, default=60, help="min deliveries for a player embedding")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="single config, few epochs (CI smoke)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    con = connect()
    df = load_deliveries(con)
    tr, va, te = (split_mask(df, s) for s in (config.TRAIN_SEASONS, config.VAL_SEASONS, config.TEST_SEASONS))
    train_df, val_df, test_df = df[tr], df[va], df[te]
    print(f"Deliveries: train={len(train_df):,} val={len(val_df):,} test={len(test_df):,}")

    # Vocabularies from train+val seasons only (test players unseen at that time map to UNK).
    fit_df = df[tr | va]
    batter_vocab = build_vocab(fit_df["batter_id"], args.min_count)
    bowler_vocab = build_vocab(fit_df["bowler_id"], args.min_count)
    venue_vocab = build_vocab(fit_df["venue_id"].astype(str), 300)
    vocab_sizes = (len(batter_vocab) + 1, len(bowler_vocab) + 1, len(venue_vocab) + 1)

    enc = {name: encode(d, batter_vocab, bowler_vocab, venue_vocab)
           for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
    tens = {k: to_tensors(v) for k, v in enc.items()}

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    grid = DEFAULT_GRID if not args.quick else {k: v[:1] for k, v in DEFAULT_GRID.items()}
    epochs = args.epochs if not args.quick else 2
    keys = list(grid)
    best = None
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        with mlflow.start_run(run_name=f"sweep-emb{params['emb_dim']}-h{'x'.join(map(str, params['hidden']))}"):
            mlflow.log_params({**{k: str(v) for k, v in params.items()},
                               "min_count": args.min_count, "batch": args.batch,
                               "n_batters": vocab_sizes[0], "n_bowlers": vocab_sizes[1]})
            t0 = time.time()
            model, val_loss, _ = train_one(params, vocab_sizes, tens["train"], tens["val"],
                                           epochs, args.batch, args.seed)
            mlflow.log_metrics({"best_val_loss": val_loss, "train_seconds": time.time() - t0})
            print(f"{params} -> val log loss {val_loss:.4f}")
            if best is None or val_loss < best[1]:
                best = (params, val_loss, model)

    params, _, model = best
    # ---- Temperature scaling on validation season ----
    val_logits = predict_logits(model, tens["val"])
    temperature = fit_temperature(val_logits, tens["val"][4])
    model.temperature.fill_(temperature)

    def probs(split, calibrated=True):
        logits = predict_logits(model, tens[split])
        if calibrated:
            logits = logits / temperature
        return torch.softmax(logits, -1).numpy()

    y_test = enc["test"].y
    p_raw, p_cal = probs("test", False), probs("test", True)
    p_freq = frequency_baseline(enc["train"].y, len(y_test))
    p_ctx = context_baseline(train_df, test_df)
    metrics = {
        "test_log_loss": log_loss(p_cal, y_test),
        "test_log_loss_uncalibrated": log_loss(p_raw, y_test),
        "test_log_loss_baseline_frequency": log_loss(p_freq, y_test),
        "test_log_loss_baseline_context": log_loss(p_ctx, y_test),
        "val_log_loss": log_loss(probs("val"), enc["val"].y),
        "test_ece_uncalibrated": expected_calibration_error(p_raw, y_test),
        "test_ece_calibrated": expected_calibration_error(p_cal, y_test),
        "test_accuracy": float((p_cal.argmax(1) == y_test).mean()),
        "temperature": temperature,
        "n_train": int(len(enc["train"].y)),
        "n_val": int(len(enc["val"].y)),
        "n_test": int(len(y_test)),
    }
    metrics["improvement_vs_frequency_pct"] = 100 * (1 - metrics["test_log_loss"] / metrics["test_log_loss_baseline_frequency"])

    # ---- Persist artifacts used by the simulator / API ----
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.ARTIFACT_DIR / "model.pt")
    names = dict(con.execute("SELECT player_id, player_name FROM dim_player").fetchall())
    meta = {
        "outcomes": config.OUTCOMES,
        "numeric_features": NUMERIC_FEATURES,
        "batter_vocab": batter_vocab,
        "bowler_vocab": bowler_vocab,
        "venue_vocab": venue_vocab,
        "temperature": temperature,
        "extra_runs_dist": extra_runs_distribution(train_df),
        "bowler_phase_usage": bowler_phase_usage(con, config.VAL_SEASONS[1]),
        "player_names": names,
        "best_params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
        "train_seasons": config.TRAIN_SEASONS,
        "val_seasons": config.VAL_SEASONS,
        "test_seasons": config.TEST_SEASONS,
    }
    (config.ARTIFACT_DIR / "meta.json").write_text(json.dumps(meta))
    (config.ARTIFACT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    con.close()

    with mlflow.start_run(run_name="final-calibrated"):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(config.ARTIFACT_DIR / "model.pt"))
        mlflow.log_artifact(str(config.ARTIFACT_DIR / "model_metrics.json"))
        mlflow.set_tag("stage", "production-candidate")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
