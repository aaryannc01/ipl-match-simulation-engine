"""PyTorch delivery-outcome network with learned player and venue embeddings."""
from __future__ import annotations

import torch
from torch import nn

from ipl_engine.config import N_CLASSES


class DeliveryNet(nn.Module):
    """Predicts a distribution over 8 delivery outcomes.

    Inputs: batter id, bowler id, venue id (index 0 = unknown/rare) and a vector of
    numeric match-state features. Each categorical id gets a learned embedding.
    """

    def __init__(
        self,
        n_batters: int,
        n_bowlers: int,
        n_venues: int,
        n_numeric: int,
        batter_dim: int = 16,
        bowler_dim: int = 16,
        venue_dim: int = 4,
        hidden: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = dict(n_batters=n_batters, n_bowlers=n_bowlers, n_venues=n_venues,
                           n_numeric=n_numeric, batter_dim=batter_dim, bowler_dim=bowler_dim,
                           venue_dim=venue_dim, hidden=list(hidden), dropout=dropout)
        self.batter_emb = nn.Embedding(n_batters, batter_dim)
        self.bowler_emb = nn.Embedding(n_bowlers, bowler_dim)
        self.venue_emb = nn.Embedding(n_venues, venue_dim)
        for emb in (self.batter_emb, self.bowler_emb, self.venue_emb):
            nn.init.normal_(emb.weight, std=0.05)

        layers: list[nn.Module] = []
        d_in = batter_dim + bowler_dim + venue_dim + n_numeric
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, N_CLASSES))
        self.mlp = nn.Sequential(*layers)
        # Calibration temperature (fitted post-hoc on the validation season)
        self.register_buffer("temperature", torch.ones(1))

    def logits(self, batter, bowler, venue, numeric) -> torch.Tensor:
        x = torch.cat([self.batter_emb(batter), self.bowler_emb(bowler),
                       self.venue_emb(venue), numeric], dim=-1)
        return self.mlp(x)

    def forward(self, batter, bowler, venue, numeric) -> torch.Tensor:
        """Temperature-scaled logits."""
        return self.logits(batter, bowler, venue, numeric) / self.temperature

    # ---- fast inference path used by the Monte Carlo engine ----------------------
    @torch.no_grad()
    def precompute(self) -> None:
        """Fold embeddings into the first linear layer: W1 @ [e_b, e_w, e_v, x] =
        T_b[b] + T_w[w] + T_v[v] + W_x @ x, so simulation steps skip the concat."""
        first: nn.Linear = self.mlp[0]
        db, dw = self.batter_emb.embedding_dim, self.bowler_emb.embedding_dim
        dv = self.venue_emb.embedding_dim
        w = first.weight
        self._tb = self.batter_emb.weight @ w[:, :db].T
        self._tw = self.bowler_emb.weight @ w[:, db:db + dw].T
        self._tv = self.venue_emb.weight @ w[:, db + dw:db + dw + dv].T + first.bias
        self._wx = w[:, db + dw + dv:].T.contiguous()
        self._rest = self.mlp[1:]

    @torch.inference_mode()
    def fast_forward(self, batter, bowler, venue, numeric) -> torch.Tensor:
        if not hasattr(self, "_tb"):
            self.precompute()
        h = (self._tb.index_select(0, batter) + self._tw.index_select(0, bowler)
             + self._tv.index_select(0, venue)).addmm_(numeric, self._wx)
        return self._rest(h) / self.temperature

    @classmethod
    def from_checkpoint(cls, path) -> DeliveryNet:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def save(self, path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)
