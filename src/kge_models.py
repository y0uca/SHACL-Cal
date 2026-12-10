"""GPU-accelerated Knowledge Graph Embedding backbones (TransE, DistMult, ComplEx, RotatE)
with standard self-adversarial negative sampling (Sun et al., ICLR 2019) and
Semantic-Aware Loss (Sem-Loss; Hubert et al., ESWC 2024).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class KGEModel(nn.Module):
    """Unified KGE scoring module supporting TransE, DistMult, ComplEx, and RotatE."""

    def __init__(
        self,
        model_name: str,
        num_entities: int,
        num_relations: int,
        dim: int = 200,
        gamma: float = 9.0,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.dim = dim
        self.gamma = gamma

        self.ent_dim = dim * 2 if model_name in ("ComplEx", "RotatE") else dim
        self.rel_dim = dim * 2 if model_name == "ComplEx" else dim

        self.ent_emb = nn.Embedding(num_entities, self.ent_dim)
        self.rel_emb = nn.Embedding(num_relations, self.rel_dim)

        self.emb_range = (gamma + 2.0) / dim
        nn.init.uniform_(self.ent_emb.weight, -self.emb_range, self.emb_range)
        nn.init.uniform_(self.rel_emb.weight, -self.emb_range, self.emb_range)

    def _score_embedded(self, he: torch.Tensor, re: torch.Tensor, te: torch.Tensor) -> torch.Tensor:
        """Broadcast-compatible triple scorer for (he, re, te) tensors."""
        if self.model_name == "TransE":
            return self.gamma - torch.norm(he + re - te, p=1, dim=-1)

        if self.model_name == "DistMult":
            return torch.sum(he * re * te, dim=-1)

        if self.model_name == "ComplEx":
            h_re, h_im = torch.chunk(he, 2, dim=-1)
            r_re, r_im = torch.chunk(re, 2, dim=-1)
            t_re, t_im = torch.chunk(te, 2, dim=-1)
            return torch.sum(
                h_re * r_re * t_re
                + h_re * r_im * t_im
                + h_im * r_re * t_im
                - h_im * r_im * t_re,
                dim=-1,
            )

        if self.model_name == "RotatE":
            pi = math.pi
            h_re, h_im = torch.chunk(he, 2, dim=-1)
            t_re, t_im = torch.chunk(te, 2, dim=-1)
            phase = re / (self.emb_range / pi)
            r_re = torch.cos(phase)
            r_im = torch.sin(phase)
            re_diff = (h_re * r_re - h_im * r_im) - t_re
            im_diff = (h_re * r_im + h_im * r_re) - t_im
            dist = torch.sqrt(re_diff * re_diff + im_diff * im_diff + 1e-12).sum(dim=-1)
            return self.gamma - dist

        raise ValueError(f"Unsupported model: {self.model_name}")

    def score_triples(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Score triples (h, r, t) of shape (...,). Higher is better."""
        return self._score_embedded(self.ent_emb(h), self.rel_emb(r), self.ent_emb(t))

    @torch.no_grad()
    def score_all_tails(self, h: torch.Tensor, r: torch.Tensor, ent_chunk: int = 4096) -> torch.Tensor:
        """Compute scores for (h, r, e) for all entities e in [0, |E|). Returns (B, |E|)."""
        B = h.size(0)
        he = self.ent_emb(h)
        re = self.rel_emb(r)
        all_e = self.ent_emb.weight  # (|E|, D)

        if self.model_name == "DistMult":
            return (he * re) @ all_e.t()

        if self.model_name == "ComplEx":
            h_re, h_im = torch.chunk(he, 2, dim=-1)
            r_re, r_im = torch.chunk(re, 2, dim=-1)
            e_re, e_im = torch.chunk(all_e, 2, dim=-1)
            q_re = h_re * r_re - h_im * r_im
            q_im = h_re * r_im + h_im * r_re
            return q_re @ e_re.t() + q_im @ e_im.t()

        if self.model_name == "TransE":
            q = he + re  # (B, D)
            out = torch.empty((B, self.num_entities), device=h.device, dtype=he.dtype)
            for start in range(0, self.num_entities, ent_chunk):
                end = min(start + ent_chunk, self.num_entities)
                ec = all_e[start:end]
                out[:, start:end] = self.gamma - torch.cdist(q, ec, p=1)
            return out

        if self.model_name == "RotatE":
            pi = math.pi
            h_re, h_im = torch.chunk(he, 2, dim=-1)
            phase = re / (self.emb_range / pi)
            r_re = torch.cos(phase)
            r_im = torch.sin(phase)
            q_re = h_re * r_re - h_im * r_im  # (B, D)
            q_im = h_re * r_im + h_im * r_re  # (B, D)
            e_re, e_im = torch.chunk(all_e, 2, dim=-1)
            out = torch.empty((B, self.num_entities), device=h.device, dtype=he.dtype)
            for start in range(0, self.num_entities, ent_chunk):
                end = min(start + ent_chunk, self.num_entities)
                # (B, C, D)
                dr = q_re.unsqueeze(1) - e_re[start:end].unsqueeze(0)
                di = q_im.unsqueeze(1) - e_im[start:end].unsqueeze(0)
                out[:, start:end] = self.gamma - torch.sqrt(dr * dr + di * di + 1e-12).sum(dim=-1)
            return out

        raise ValueError(self.model_name)

    @torch.no_grad()
    def score_all_heads(self, r: torch.Tensor, t: torch.Tensor, ent_chunk: int = 4096) -> torch.Tensor:
        """Compute scores for (e, r, t) for all entities e in [0, |E|). Returns (B, |E|)."""
        B = t.size(0)
        re = self.rel_emb(r)
        te = self.ent_emb(t)
        all_e = self.ent_emb.weight

        if self.model_name == "DistMult":
            return (re * te) @ all_e.t()

        if self.model_name == "ComplEx":
            r_re, r_im = torch.chunk(re, 2, dim=-1)
            t_re, t_im = torch.chunk(te, 2, dim=-1)
            e_re, e_im = torch.chunk(all_e, 2, dim=-1)
            # Re(h * r * conj(t)) = h_re*(r_re*t_re + r_im*t_im) + h_im*(r_re*t_im - r_im*t_re)
            q_re = r_re * t_re + r_im * t_im
            q_im = r_re * t_im - r_im * t_re
            return q_re @ e_re.t() + q_im @ e_im.t()

        if self.model_name == "TransE":
            q = te - re
            out = torch.empty((B, self.num_entities), device=t.device, dtype=te.dtype)
            for start in range(0, self.num_entities, ent_chunk):
                end = min(start + ent_chunk, self.num_entities)
                ec = all_e[start:end]
                out[:, start:end] = self.gamma - torch.cdist(q, ec, p=1)
            return out

        if self.model_name == "RotatE":
            # |h o r - t| = |h - t o conj(r)| because |r_j| = 1
            pi = math.pi
            t_re, t_im = torch.chunk(te, 2, dim=-1)
            phase = re / (self.emb_range / pi)
            r_re = torch.cos(phase)
            r_im = torch.sin(phase)
            q_re = t_re * r_re + t_im * r_im
            q_im = t_im * r_re - t_re * r_im
            e_re, e_im = torch.chunk(all_e, 2, dim=-1)
            out = torch.empty((B, self.num_entities), device=t.device, dtype=te.dtype)
            for start in range(0, self.num_entities, ent_chunk):
                end = min(start + ent_chunk, self.num_entities)
                dr = e_re[start:end].unsqueeze(0) - q_re.unsqueeze(1)
                di = e_im[start:end].unsqueeze(0) - q_im.unsqueeze(1)
                out[:, start:end] = self.gamma - torch.sqrt(dr * dr + di * di + 1e-12).sum(dim=-1)
            return out

        raise ValueError(self.model_name)


def train_kge_model(
    model_name: str,
    train_triples: np.ndarray,
    num_entities: int,
    num_relations: int,
    seed: int = 42,
    dim: int = 200,
    epochs: int = 120,
    batch_size: int = 1024,
    num_neg: int = 64,
    lr: float = 1e-3,
    reg_weight: float = 1e-5,
    adv_temp: float = 1.0,
    gamma: float = 9.0,
    sem_loss: bool = False,
    dom_ok_mask: Optional[np.ndarray] = None,
    ran_ok_mask: Optional[np.ndarray] = None,
    sem_alpha: float = 0.5,
    device: str = "cuda",
) -> KGEModel:
    """Train a KGE model with self-adversarial negative sampling (or Hubert et al. ESWC 2024 Sem-Loss).

    When sem_loss=True:
      Following Hubert et al. (ESWC 2024), semantically invalid negative samples (violating
      declared rdfs:domain/rdfs:range) receive higher penalty weight (1 + sem_alpha) while
      semantically valid negatives receive weight (1 - sem_alpha * 0.5), encouraging the KGE
      embedding space to push schema-violating candidates down during training.
    """
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    model = KGEModel(
        model_name=model_name,
        num_entities=num_entities,
        num_relations=num_relations,
        dim=dim,
        gamma=gamma,
    ).to(dev)

    use_fused = dev.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=use_fused)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    tr_tensor = torch.as_tensor(train_triples, dtype=torch.long, device=dev)
    n_train = tr_tensor.size(0)

    dom_ok_t = torch.as_tensor(dom_ok_mask, dtype=torch.bool, device=dev) if (sem_loss and dom_ok_mask is not None) else None
    ran_ok_t = torch.as_tensor(ran_ok_mask, dtype=torch.bool, device=dev) if (sem_loss and ran_ok_mask is not None) else None

    # Frequency-based subsampling weights (Sun et al., ICLR 2019)
    hr_counts: Dict[Tuple[int, int], int] = {}
    tr_counts: Dict[Tuple[int, int], int] = {}
    for h, r, t in train_triples:
        hr_counts[(int(h), int(r))] = hr_counts.get((int(h), int(r)), 0) + 1
        tr_counts[(int(t), int(r))] = tr_counts.get((int(t), int(r)), 0) + 1
    sub_w = np.array(
        [1.0 / math.sqrt(hr_counts[(int(h), int(r))] + tr_counts[(int(t), int(r))] + 4.0) for h, r, t in train_triples],
        dtype=np.float32,
    )
    sub_w_t = torch.as_tensor(sub_w, device=dev)

    model.train()
    use_amp = dev.type == "cuda"
    for epoch in range(epochs):
        perm = torch.randperm(n_train, device=dev)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = tr_tensor[idx]
            bw = sub_w_t[idx]
            h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
            B = h.size(0)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                he = model.ent_emb(h)
                re = model.rel_emb(r)
                te = model.ent_emb(t)
                pos_score = model._score_embedded(he, re, te)
                pos_loss = -F.logsigmoid(pos_score.float())

                # Corrupt half heads, half tails (broadcast he/re/te without repeated embedding lookups!)
                half = num_neg // 2
                neg_t = torch.randint(0, num_entities, (B, half), device=dev)
                neg_h = torch.randint(0, num_entities, (B, num_neg - half), device=dev)

                s_neg_t = model._score_embedded(he.unsqueeze(1), re.unsqueeze(1), model.ent_emb(neg_t))
                s_neg_h = model._score_embedded(model.ent_emb(neg_h), re.unsqueeze(1), te.unsqueeze(1))
                neg_scores = torch.cat([s_neg_t, s_neg_h], dim=1)  # (B, num_neg)

                with torch.no_grad():
                    adv_w = F.softmax(neg_scores.float() * adv_temp, dim=1)

                neg_terms = -F.logsigmoid(-neg_scores.float())  # (B, num_neg)

                if sem_loss and dom_ok_t is not None and ran_ok_t is not None:
                    r_exp_t = r.unsqueeze(1).expand_as(neg_t)
                    r_exp_h = r.unsqueeze(1).expand_as(neg_h)
                    valid_t = ran_ok_t[r_exp_t, neg_t]
                    valid_h = dom_ok_t[r_exp_h, neg_h]
                    is_sem_valid = torch.cat([valid_t, valid_h], dim=1)
                    sem_mult = torch.where(
                        is_sem_valid,
                        torch.full_like(neg_terms, 1.0 - 0.3 * sem_alpha),
                        torch.full_like(neg_terms, 1.0 + sem_alpha),
                    )
                    neg_loss = (adv_w * sem_mult * neg_terms).sum(dim=1)
                else:
                    neg_loss = (adv_w * neg_terms).sum(dim=1)

                loss = ((pos_loss.float() + neg_loss) * bw).sum() / bw.sum()

                if reg_weight > 0.0 and model_name in ("DistMult", "ComplEx"):
                    reg = (
                        he.float().pow(3).abs().mean()
                        + re.float().pow(3).abs().mean()
                        + te.float().pow(3).abs().mean()
                    )
                    loss = loss + reg_weight * reg

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        scheduler.step()

    model.eval()
    return model
