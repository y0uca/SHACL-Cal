"""Post-hoc Calibration and Neuro-Symbolic Reranking methods for Knowledge Graph Link Prediction.

Implements:
  - VanillaCalibrator : Raw KGE scores (with sigmoid for probabilities)
  - PlattCalibrator   : Global & relation-aware Platt scaling (Tabacof & Costabello, ICLR 2020)
  - IsotonicCalibrator: Non-parametric Isotonic regression (Tabacof & Costabello, ICLR 2020)
  - HardTypeFilter    : Post-hoc hard domain/range masking (Krompass et al., ISWC 2015) + Platt
  - SHACLCal          : Proposed Lagrangian Dual SHACL-Guided Calibration & Reranking
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression

from datasets import SchemaKGDataset
from kge_models import KGEModel
from shacl_engine import CONSTRAINT_NAMES, SHACLViolationStore


@dataclass
class CalibBatch:
    """Validation/Test triple batch with pre-extracted KGE scores and SHACL violation energies."""
    triples: np.ndarray        # (N, 3)
    labels: np.ndarray         # (N,) float32 in {0, 1}
    raw_scores: np.ndarray     # (N,) float32
    v_feats: np.ndarray        # (N, M) float32  (combined or directional violation energies)
    is_tail: np.ndarray        # (N,) bool (True if tail-corrupted/evaluated, False if head)
    neg_type: np.ndarray       # (N,) int8: 0=positive, 1=uniform_neg, 2=hard_neg


@torch.no_grad()
def build_calibration_batch(
    model: KGEModel,
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    triples: np.ndarray,
    neg_per_pos_uniform: int = 2,
    neg_per_pos_hard: int = 2,
    seed: int = 42,
    batch_size: int = 256,
    device: str = "cuda",
) -> CalibBatch:
    """Construct balanced positive + uniform/hard negative triples for calibration fitting or testing."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    E = ds.num_entities
    N = len(triples)

    all_h: List[int] = []
    all_r: List[int] = []
    all_t: List[int] = []
    all_y: List[float] = []
    all_is_tail: List[bool] = []
    all_ntype: List[int] = []

    # Pre-score top-K candidates in batches for hard negative mining
    hard_tails: List[np.ndarray] = []
    hard_heads: List[np.ndarray] = []
    top_k_mine = 64

    if neg_per_pos_hard > 0:
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch = triples[start:end]
            hb = torch.as_tensor(batch[:, 0], dtype=torch.long, device=dev)
            rb = torch.as_tensor(batch[:, 1], dtype=torch.long, device=dev)
            tb = torch.as_tensor(batch[:, 2], dtype=torch.long, device=dev)

            st = model.score_all_tails(hb, rb)
            _, idx_t = torch.topk(st, k=min(top_k_mine, E), dim=1)
            hard_tails.append(idx_t.cpu().numpy())

            sh = model.score_all_heads(rb, tb)
            _, idx_h = torch.topk(sh, k=min(top_k_mine, E), dim=1)
            hard_heads.append(idx_h.cpu().numpy())

        hard_tails_arr = np.concatenate(hard_tails, axis=0)
        hard_heads_arr = np.concatenate(hard_heads, axis=0)
    else:
        hard_tails_arr = np.zeros((N, 1), dtype=np.int64)
        hard_heads_arr = np.zeros((N, 1), dtype=np.int64)

    for i in range(N):
        h, r, t = int(triples[i, 0]), int(triples[i, 1]), int(triples[i, 2])
        true_tails = ds.all_true_hr.get((h, r), set())
        true_heads = ds.all_true_tr.get((t, r), set())

        # Positive (add once for tail perspective, once for head perspective if we want symmetry,
        # or randomly assign perspective while keeping both head & tail violation energies!)
        is_t_pos = bool(i % 2 == 0)
        all_h.append(h)
        all_r.append(r)
        all_t.append(t)
        all_y.append(1.0)
        all_is_tail.append(is_t_pos)
        all_ntype.append(0)

        # Uniform negatives (half tail corruption, half head corruption)
        for u in range(neg_per_pos_uniform):
            corrupt_tail = (u % 2 == 0)
            if corrupt_tail:
                cand = int(rng.integers(0, E))
                while cand in true_tails:
                    cand = int(rng.integers(0, E))
                all_h.append(h); all_r.append(r); all_t.append(cand)
                all_y.append(0.0); all_is_tail.append(True); all_ntype.append(1)
            else:
                cand = int(rng.integers(0, E))
                while cand in true_heads:
                    cand = int(rng.integers(0, E))
                all_h.append(cand); all_r.append(r); all_t.append(t)
                all_y.append(0.0); all_is_tail.append(False); all_ntype.append(1)

        # Hard negatives from top-K model predictions (excluding all known true triples)
        if neg_per_pos_hard > 0:
            t_cands = [int(c) for c in hard_tails_arr[i] if int(c) not in true_tails]
            h_cands = [int(c) for c in hard_heads_arr[i] if int(c) not in true_heads]
            for u in range(neg_per_pos_hard):
                corrupt_tail = (u % 2 == 0)
                if corrupt_tail and t_cands:
                    cand = t_cands[int(rng.integers(0, min(len(t_cands), 25)))]
                    all_h.append(h); all_r.append(r); all_t.append(cand)
                    all_y.append(0.0); all_is_tail.append(True); all_ntype.append(2)
                elif (not corrupt_tail) and h_cands:
                    cand = h_cands[int(rng.integers(0, min(len(h_cands), 25)))]
                    all_h.append(cand); all_r.append(r); all_t.append(t)
                    all_y.append(0.0); all_is_tail.append(False); all_ntype.append(2)
                else:
                    cand = int(rng.integers(0, E))
                    while cand in true_tails:
                        cand = int(rng.integers(0, E))
                    all_h.append(h); all_r.append(r); all_t.append(cand)
                    all_y.append(0.0); all_is_tail.append(True); all_ntype.append(2)

    tri_arr = np.stack([all_h, all_r, all_t], axis=1).astype(np.int64)
    y_arr = np.asarray(all_y, dtype=np.float32)
    is_tail_arr = np.asarray(all_is_tail, dtype=bool)
    ntype_arr = np.asarray(all_ntype, dtype=np.int8)

    # Score all triples on GPU
    scores_list = []
    for start in range(0, len(tri_arr), 4096):
        end = min(start + 4096, len(tri_arr))
        hb = torch.as_tensor(tri_arr[start:end, 0], dtype=torch.long, device=dev)
        rb = torch.as_tensor(tri_arr[start:end, 1], dtype=torch.long, device=dev)
        tb = torch.as_tensor(tri_arr[start:end, 2], dtype=torch.long, device=dev)
        scores_list.append(model.score_triples(hb, rb, tb).cpu().numpy())
    raw_scores = np.concatenate(scores_list, axis=0).astype(np.float32)

    # Extract directional SHACL violation energies (for tail corruption -> v_tail[r, t]; head -> v_head[r, h])
    M = store.v_tail.shape[-1]
    v_feats = np.empty((len(tri_arr), M), dtype=np.float32)
    tail_idx = np.where(is_tail_arr)[0]
    head_idx = np.where(~is_tail_arr)[0]
    if len(tail_idx) > 0:
        v_feats[tail_idx] = store.v_tail[tri_arr[tail_idx, 1], tri_arr[tail_idx, 2]]
    if len(head_idx) > 0:
        v_feats[head_idx] = store.v_head[tri_arr[head_idx, 1], tri_arr[head_idx, 0]]

    return CalibBatch(
        triples=tri_arr,
        labels=y_arr,
        raw_scores=raw_scores,
        v_feats=v_feats,
        is_tail=is_tail_arr,
        neg_type=ntype_arr,
    )


def _compute_rel_score_stats(
    triples: np.ndarray,
    raw_scores: np.ndarray,
    num_relations: int,
    shrink_k: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Empirical-Bayes shrunk per-relation mean and std for score standardization."""
    g_mean = float(np.mean(raw_scores))
    g_std = float(max(np.std(raw_scores), 1e-4))
    r_mean = np.full(num_relations, g_mean, dtype=np.float32)
    r_std = np.full(num_relations, g_std, dtype=np.float32)
    rels = triples[:, 1]
    for r in range(num_relations):
        mask = rels == r
        cnt = int(mask.sum())
        if cnt > 0:
            w = cnt / (cnt + shrink_k)
            rm = float(raw_scores[mask].mean())
            rs = float(raw_scores[mask].std()) if cnt > 1 else g_std
            r_mean[r] = w * rm + (1.0 - w) * g_mean
            r_std[r] = max(w * rs + (1.0 - w) * g_std, 1e-4)
    return r_mean, r_std


class BaseCalibrator:
    name: str = "Base"

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore) -> "BaseCalibrator":
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        raise NotImplementedError

    def adjust_all_scores_gpu(
        self,
        raw_scores: torch.Tensor,  # (B, |E|)
        rel_ids: torch.Tensor,     # (B,)
        is_tail: bool,
        v_tensor: torch.Tensor,    # (|R|, |E|, M)
        dom_ok_t: Optional[torch.Tensor] = None,
        ran_ok_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform raw (B, |E|) KGE scores into adjusted ranking log-odds on GPU."""
        return raw_scores


class VanillaCalibrator(BaseCalibrator):
    name = "Vanilla"

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        s = np.clip(batch.raw_scores, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-s))


class PlattCalibrator(BaseCalibrator):
    """Platt Scaling (Tabacof & Costabello, ICLR 2020) — global monotonic affine sigmoid."""
    name = "Platt"

    def __init__(self, relation_aware: bool = False):
        self.relation_aware = relation_aware
        self.name = "Rel-Platt" if relation_aware else "Platt"
        self.a0 = 1.0
        self.b0 = 0.0
        self.r_mean: Optional[np.ndarray] = None
        self.r_std: Optional[np.ndarray] = None
        self.alpha_r: Optional[np.ndarray] = None
        self.beta_r: Optional[np.ndarray] = None

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore) -> "PlattCalibrator":
        R = ds.num_relations
        self.r_mean, self.r_std = _compute_rel_score_stats(val_batch.triples, val_batch.raw_scores, R)

        # Balance positive & negative class weights so calibrated probability matches 1:1 prior
        y = torch.as_tensor(val_batch.labels, dtype=torch.float32)
        n_pos = float((y == 1).sum().item())
        n_neg = float((y == 0).sum().item())
        w_sample = torch.where(y > 0.5, torch.full_like(y, 1.0), torch.full_like(y, n_pos / max(1.0, n_neg)))

        if not self.relation_aware:
            g_mean = float(val_batch.raw_scores.mean())
            g_std = float(max(val_batch.raw_scores.std(), 1e-4))
            self.r_mean[:] = g_mean
            self.r_std[:] = g_std
            s_norm = torch.as_tensor((val_batch.raw_scores - g_mean) / g_std, dtype=torch.float32)

            log_a = nn.Parameter(torch.tensor(0.0))
            b = nn.Parameter(torch.tensor(0.0))
            opt = torch.optim.LBFGS([log_a, b], lr=0.5, max_iter=100)

            def closure():
                opt.zero_grad()
                logits = F.softplus(log_a) * s_norm + b
                loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w_sample).mean()
                loss.backward()
                return loss

            opt.step(closure)
            self.a0 = float(F.softplus(log_a).item())
            self.b0 = float(b.item())
            self.alpha_r = np.full(R, self.a0, dtype=np.float32)
            self.beta_r = np.full(R, self.b0, dtype=np.float32)
        else:
            rels = torch.as_tensor(val_batch.triples[:, 1], dtype=torch.long)
            s_norm = torch.as_tensor(
                (val_batch.raw_scores - self.r_mean[val_batch.triples[:, 1]]) / self.r_std[val_batch.triples[:, 1]],
                dtype=torch.float32,
            )
            a0 = nn.Parameter(torch.tensor(0.5))
            b0 = nn.Parameter(torch.tensor(0.0))
            da = nn.Parameter(torch.zeros(R))
            db = nn.Parameter(torch.zeros(R))
            opt = torch.optim.Adam([a0, b0, da, db], lr=0.05)
            for _ in range(300):
                opt.zero_grad()
                alpha = F.softplus(a0 + da[rels])
                beta = b0 + db[rels]
                logits = alpha * s_norm + beta
                bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w_sample).mean()
                reg = 0.02 * (da.pow(2).mean() + db.pow(2).mean())
                (bce + reg).backward()
                opt.step()
            self.alpha_r = F.softplus(a0 + da).detach().numpy().astype(np.float32)
            self.beta_r = (b0 + db).detach().numpy().astype(np.float32)
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        rels = batch.triples[:, 1]
        s_norm = (batch.raw_scores - self.r_mean[rels]) / self.r_std[rels]
        logits = self.alpha_r[rels] * s_norm + self.beta_r[rels]
        logits = np.clip(logits, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))


class IsotonicCalibrator(BaseCalibrator):
    """Isotonic Regression calibration (Tabacof & Costabello, ICLR 2020)."""
    name = "Isotonic"

    def __init__(self):
        self.iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore) -> "IsotonicCalibrator":
        y = val_batch.labels
        n_pos = float((y == 1).sum())
        n_neg = float((y == 0).sum())
        sw = np.where(y > 0.5, 1.0, n_pos / max(1.0, n_neg))
        self.iso.fit(val_batch.raw_scores.astype(np.float64), y.astype(np.float64), sample_weight=sw)
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        return self.iso.predict(batch.raw_scores.astype(np.float64)).astype(np.float32)


class HardTypeFilterCalibrator(BaseCalibrator):
    """Hard Post-Hoc Type Filtering (Krompass et al., ISWC 2015) + Platt calibration.

    Strictly masks entities that fail explicit rdfs:domain / rdfs:range checks.
    Demonstrates the strengths of hard constraints on complete schemas and their
    fragility when entity types or relation signatures are incomplete.
    """
    name = "HardFilter"

    def __init__(self):
        self.platt = PlattCalibrator(relation_aware=False)
        self.dom_ok: Optional[np.ndarray] = None
        self.ran_ok: Optional[np.ndarray] = None

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore) -> "HardTypeFilterCalibrator":
        self.dom_ok, self.ran_ok, _, _ = ds.build_conformance_masks(use_eval_schema=False)
        self.platt.fit(val_batch, ds, store)
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        probs = self.platt.predict_proba_batch(batch).copy()
        rels = batch.triples[:, 1]
        heads = batch.triples[:, 0]
        tails = batch.triples[:, 2]
        ok = np.where(batch.is_tail, self.ran_ok[rels, tails], self.dom_ok[rels, heads])
        probs[~ok] = 1e-5
        return probs

    def adjust_all_scores_gpu(
        self,
        raw_scores: torch.Tensor,
        rel_ids: torch.Tensor,
        is_tail: bool,
        v_tensor: torch.Tensor,
        dom_ok_t: Optional[torch.Tensor] = None,
        ran_ok_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = ran_ok_t[rel_ids] if is_tail else dom_ok_t[rel_ids]
        return torch.where(mask, raw_scores, raw_scores - 1e4)


class SHACLCal(BaseCalibrator):
    """Proposed SHACL-Cal: Lagrangian Dual SHACL-Guided Calibration & Reranking.

    Calibrated log-odds:
        z(h, r, t) = alpha_r * s_norm(h, r, t) + beta_r - sum_{m in active} lambda_m * v_m(h, r, t)
    with alpha_r > 0 and lambda_m >= 0 learned strictly on validation data via convex
    regularized BCE + pairwise ranking loss.
    """

    def __init__(
        self,
        name: str = "SHACL-Cal",
        active_indices: Optional[Sequence[int]] = None,
        relation_aware: bool = True,
        rank_weight: float = 0.5,
        shrinkage: float = 0.02,
        lambda_reg: float = 0.005,
        max_steps: int = 500,
    ):
        self.name = name
        self.active_indices = list(range(len(CONSTRAINT_NAMES))) if active_indices is None else list(active_indices)
        self.relation_aware = relation_aware
        self.rank_weight = rank_weight
        self.shrinkage = shrinkage
        self.lambda_reg = lambda_reg
        self.max_steps = max_steps

        self.r_mean: Optional[np.ndarray] = None
        self.r_std: Optional[np.ndarray] = None
        self.alpha_r: Optional[np.ndarray] = None
        self.beta_r: Optional[np.ndarray] = None
        self.lambdas: Optional[np.ndarray] = None  # (M,) full vector (0 for inactive)

        # Cached GPU tensors for fast inference
        self._gpu_cache: Dict[str, torch.Tensor] = {}

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore) -> "SHACLCal":
        R = ds.num_relations
        M = store.v_tail.shape[-1]
        self.r_mean, self.r_std = _compute_rel_score_stats(val_batch.triples, val_batch.raw_scores, R)

        if not self.relation_aware:
            g_mean = float(val_batch.raw_scores.mean())
            g_std = float(max(val_batch.raw_scores.std(), 1e-4))
            self.r_mean[:] = g_mean
            self.r_std[:] = g_std

        rels_np = val_batch.triples[:, 1]
        s_norm_np = (val_batch.raw_scores - self.r_mean[rels_np]) / self.r_std[rels_np]

        # Sample weights balancing 1:1 positive:negative for proper probability calibration
        y_np = val_batch.labels
        n_pos = float((y_np == 1).sum())
        n_neg = float((y_np == 0).sum())
        w_np = np.where(y_np > 0.5, 1.0, n_pos / max(1.0, n_neg)).astype(np.float32)

        rels = torch.as_tensor(rels_np, dtype=torch.long)
        s_norm = torch.as_tensor(s_norm_np, dtype=torch.float32)
        y = torch.as_tensor(y_np, dtype=torch.float32)
        w = torch.as_tensor(w_np, dtype=torch.float32)
        v_all = torch.as_tensor(val_batch.v_feats, dtype=torch.float32)  # (N, M)

        active_mask = torch.zeros(M, dtype=torch.float32)
        for idx in self.active_indices:
            active_mask[idx] = 1.0

        # Build positive -> negative index groups for pairwise ranking loss
        # In build_calibration_batch, each positive is followed by K negatives.
        pos_indices = np.where(y_np > 0.5)[0]
        stride = int(pos_indices[1] - pos_indices[0]) if len(pos_indices) > 1 else 1
        can_pair = (stride > 1) and (len(y_np) == len(pos_indices) * stride)

        a0 = nn.Parameter(torch.tensor(0.8))
        b0 = nn.Parameter(torch.tensor(0.0))
        da = nn.Parameter(torch.zeros(R))
        db = nn.Parameter(torch.zeros(R))
        # Initialize raw lambda parameters smoothly (softplus(0.2) ~ 0.80)
        raw_lam = nn.Parameter(torch.full((M,), 0.2))

        params = [a0, b0, raw_lam] + ([da, db] if self.relation_aware else [])
        opt = torch.optim.Adam(params, lr=0.05)

        for _ in range(self.max_steps):
            opt.zero_grad()
            if self.relation_aware:
                alpha = F.softplus(a0 + da[rels])
                beta = b0 + db[rels]
            else:
                alpha = F.softplus(a0).expand_as(s_norm)
                beta = b0.expand_as(s_norm)

            lam = F.softplus(raw_lam) * active_mask  # strictly >= 0
            penalties = v_all @ lam
            logits = alpha * s_norm + beta - penalties

            # 1. Proper scoring rule (weighted BCE) for probability calibration
            bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).mean()

            # 2. Pairwise logistic ranking loss on validation positive vs negative candidates
            if can_pair and self.rank_weight > 0.0:
                z_mat = logits.view(-1, stride)
                z_pos = z_mat[:, :1]       # (N_pos, 1)
                z_neg = z_mat[:, 1:]       # (N_pos, stride-1)
                rank_loss = F.softplus(-(z_pos - z_neg)).mean()
            else:
                rank_loss = torch.tensor(0.0)

            # 3. Empirical-Bayes shrinkage on relation-specific offsets + tiny L2 on lambda
            reg = self.lambda_reg * lam.pow(2).sum()
            if self.relation_aware:
                reg = reg + self.shrinkage * (da.pow(2).mean() + db.pow(2).mean())

            loss = bce + self.rank_weight * rank_loss + reg
            loss.backward()
            opt.step()

        with torch.no_grad():
            if self.relation_aware:
                alpha_raw = F.softplus(a0 + da)
                beta_raw = b0 + db
            else:
                alpha_raw = torch.full((R,), float(F.softplus(a0).item()))
                beta_raw = torch.full((R,), float(b0.item()))
            lam_raw = F.softplus(raw_lam) * active_mask
            z_rank = alpha_raw[rels] * s_norm + beta_raw[rels] - (v_all @ lam_raw)

        # Stage 2: Exact temperature-bias rescaling on pure BCE (preserves ranking identically,
        # eliminates overconfidence induced by the pairwise ranking regularizer).
        log_inv_t = nn.Parameter(torch.tensor(0.0))
        bias_c = nn.Parameter(torch.tensor(0.0))
        opt_t = torch.optim.LBFGS([log_inv_t, bias_c], lr=0.5, max_iter=100)

        def _t_closure():
            opt_t.zero_grad()
            inv_t = F.softplus(log_inv_t)
            logits_t = inv_t * z_rank + bias_c
            loss_t = (F.binary_cross_entropy_with_logits(logits_t, y, reduction="none") * w).mean()
            loss_t.backward()
            return loss_t

        opt_t.step(_t_closure)

        with torch.no_grad():
            inv_t = float(F.softplus(log_inv_t).item())
            c_val = float(bias_c.item())
            self.alpha_r = (alpha_raw.numpy() * inv_t).astype(np.float32)
            self.beta_r = (beta_raw.numpy() * inv_t + c_val).astype(np.float32)
            self.lambdas = (lam_raw.numpy() * inv_t).astype(np.float32)

        self._gpu_cache.clear()
        return self

    def _ensure_gpu_cache(self, device: torch.device) -> None:
        key = str(device)
        if self._gpu_cache.get("_dev") == key:
            return
        self._gpu_cache = {
            "_dev": key,
            "r_mean": torch.as_tensor(self.r_mean, device=device),
            "r_std": torch.as_tensor(self.r_std, device=device),
            "alpha_r": torch.as_tensor(self.alpha_r, device=device),
            "beta_r": torch.as_tensor(self.beta_r, device=device),
            "lambdas": torch.as_tensor(self.lambdas, device=device),
        }

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        rels = batch.triples[:, 1]
        s_norm = (batch.raw_scores - self.r_mean[rels]) / self.r_std[rels]
        penalties = batch.v_feats @ self.lambdas
        logits = self.alpha_r[rels] * s_norm + self.beta_r[rels] - penalties
        logits = np.clip(logits, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def adjust_all_scores_gpu(
        self,
        raw_scores: torch.Tensor,
        rel_ids: torch.Tensor,
        is_tail: bool,
        v_tensor: torch.Tensor,
        dom_ok_t: Optional[torch.Tensor] = None,
        ran_ok_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._ensure_gpu_cache(raw_scores.device)
        rm = self._gpu_cache["r_mean"][rel_ids].unsqueeze(1)
        rs = self._gpu_cache["r_std"][rel_ids].unsqueeze(1)
        ar = self._gpu_cache["alpha_r"][rel_ids].unsqueeze(1)
        br = self._gpu_cache["beta_r"][rel_ids].unsqueeze(1)
        lam = self._gpu_cache["lambdas"]  # (M,)

        s_norm = (raw_scores - rm) / rs
        # v_tensor[rel_ids]: (B, |E|, M) (possibly float16) -> cast to float32 -> dot lam -> (B, |E|)
        penalties = torch.einsum("bem,m->be", v_tensor[rel_ids].float(), lam)
        return ar * s_norm + br - penalties

    def get_lambda_dict(self) -> Dict[str, float]:
        return {name: float(self.lambdas[i]) for i, name in enumerate(CONSTRAINT_NAMES)}
