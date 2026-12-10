"""Comprehensive 4-Dimensional Evaluation Suite for ESWC Link Prediction:
  1. Link Prediction Accuracy : Filtered MRR, Hits@1, Hits@3, Hits@10
  2. Semantic Validity        : Exact Sem@1, Sem@3, Sem@10 (Hubert et al., SWJ 2023)
  3. Probability Calibration  : ECE (15-bin), Brier Score, NLL, AUROC (Uniform & Hard/Mixed)
  4. Cross-Seed Stability     : Top-K Jaccard@1/3/10, RBO@10, inter-seed RankStd
                                (Meroue, Gandon & Monnin, ESWC 2026)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

from calibrators import BaseCalibrator, CalibBatch
from datasets import SchemaKGDataset
from kge_models import KGEModel
from shacl_engine import SHACLViolationStore


@dataclass
class RankingEvalResult:
    mrr: float
    hits1: float
    hits3: float
    hits10: float
    sem1: float
    sem3: float
    sem10: float
    # Per-query arrays for statistical significance & cross-seed stability
    ranks_tail: np.ndarray     # (N,) int32
    ranks_head: np.ndarray     # (N,) int32
    top10_tail: np.ndarray     # (N, 10) int32
    top10_head: np.ndarray     # (N, 10) int32
    sem10_tail: np.ndarray     # (N,) float32
    sem10_head: np.ndarray     # (N,) float32


@torch.no_grad()
def evaluate_ranking_and_semantics(
    model: KGEModel,
    calibrator: BaseCalibrator,
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    triples: np.ndarray,
    batch_size: int = 128,
    device: str = "cuda",
) -> RankingEvalResult:
    """Exact GPU filtered link prediction + Sem@K evaluation (both head & tail queries)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    N = len(triples)

    # Ground-truth evaluation schema for Sem@K
    eval_dom_ok, eval_ran_ok, eval_has_dom, eval_has_ran = ds.build_conformance_masks(use_eval_schema=True)
    eval_dom_ok_t = torch.as_tensor(eval_dom_ok, dtype=torch.bool, device=dev)
    eval_ran_ok_t = torch.as_tensor(eval_ran_ok, dtype=torch.bool, device=dev)

    # Visible schema for HardTypeFilter baseline
    vis_dom_ok, vis_ran_ok, _, _ = ds.build_conformance_masks(use_eval_schema=False)
    vis_dom_ok_t = torch.as_tensor(vis_dom_ok, dtype=torch.bool, device=dev)
    vis_ran_ok_t = torch.as_tensor(vis_ran_ok, dtype=torch.bool, device=dev)

    v_head_t = torch.as_tensor(store.v_head, dtype=torch.float16, device=dev)
    v_tail_t = torch.as_tensor(store.v_tail, dtype=torch.float16, device=dev)

    ranks_t = np.empty(N, dtype=np.int32)
    ranks_h = np.empty(N, dtype=np.int32)
    top10_t = np.empty((N, 10), dtype=np.int32)
    top10_h = np.empty((N, 10), dtype=np.int32)

    sem1_t = np.empty(N, dtype=np.float32)
    sem3_t = np.empty(N, dtype=np.float32)
    sem10_t = np.empty(N, dtype=np.float32)
    sem1_h = np.empty(N, dtype=np.float32)
    sem3_h = np.empty(N, dtype=np.float32)
    sem10_h = np.empty(N, dtype=np.float32)

    valid_sem_t = np.zeros(N, dtype=bool)
    valid_sem_h = np.zeros(N, dtype=bool)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = triples[start:end]
        B = end - start

        hb = torch.as_tensor(batch[:, 0], dtype=torch.long, device=dev)
        rb = torch.as_tensor(batch[:, 1], dtype=torch.long, device=dev)
        tb = torch.as_tensor(batch[:, 2], dtype=torch.long, device=dev)

        # Tail prediction: (h, r, ?)
        raw_t = model.score_all_tails(hb, rb)
        adj_t = calibrator.adjust_all_scores_gpu(raw_t, rb, True, v_tail_t, vis_dom_ok_t, vis_ran_ok_t)
        target_scores_t = adj_t[torch.arange(B, device=dev), tb].clone()

        # Filtered setting: mask all other known true tails
        for i in range(B):
            h_i, r_i, t_i = int(batch[i, 0]), int(batch[i, 1]), int(batch[i, 2])
            known = ds.all_true_hr.get((h_i, r_i))
            if known:
                other = [e for e in known if e != t_i]
                if other:
                    adj_t[i, other] = -1e9
        adj_t[torch.arange(B, device=dev), tb] = target_scores_t

        # Exact realistic/average tie-breaking rank
        gt = (adj_t > target_scores_t.unsqueeze(1)).sum(dim=1)
        eq = (adj_t == target_scores_t.unsqueeze(1)).sum(dim=1)
        rank_b_t = (gt + 1 + (eq - 1) // 2).cpu().numpy()
        ranks_t[start:end] = rank_b_t

        # Top-10 predicted entities for Sem@K and stability
        _, idx10_t = torch.topk(adj_t, k=10, dim=1)
        top10_t[start:end] = idx10_t.cpu().numpy()
        sem_hits_t = eval_ran_ok_t[rb.unsqueeze(1), idx10_t].float()  # (B, 10)
        sem1_t[start:end] = sem_hits_t[:, :1].mean(dim=1).cpu().numpy()
        sem3_t[start:end] = sem_hits_t[:, :3].mean(dim=1).cpu().numpy()
        sem10_t[start:end] = sem_hits_t[:, :10].mean(dim=1).cpu().numpy()
        valid_sem_t[start:end] = eval_has_ran[batch[:, 1]]

        # Head prediction: (?, r, t)
        raw_h = model.score_all_heads(rb, tb)
        adj_h = calibrator.adjust_all_scores_gpu(raw_h, rb, False, v_head_t, vis_dom_ok_t, vis_ran_ok_t)
        target_scores_h = adj_h[torch.arange(B, device=dev), hb].clone()

        for i in range(B):
            h_i, r_i, t_i = int(batch[i, 0]), int(batch[i, 1]), int(batch[i, 2])
            known = ds.all_true_tr.get((t_i, r_i))
            if known:
                other = [e for e in known if e != h_i]
                if other:
                    adj_h[i, other] = -1e9
        adj_h[torch.arange(B, device=dev), hb] = target_scores_h

        gt = (adj_h > target_scores_h.unsqueeze(1)).sum(dim=1)
        eq = (adj_h == target_scores_h.unsqueeze(1)).sum(dim=1)
        rank_b_h = (gt + 1 + (eq - 1) // 2).cpu().numpy()
        ranks_h[start:end] = rank_b_h

        _, idx10_h = torch.topk(adj_h, k=10, dim=1)
        top10_h[start:end] = idx10_h.cpu().numpy()
        sem_hits_h = eval_dom_ok_t[rb.unsqueeze(1), idx10_h].float()
        sem1_h[start:end] = sem_hits_h[:, :1].mean(dim=1).cpu().numpy()
        sem3_h[start:end] = sem_hits_h[:, :3].mean(dim=1).cpu().numpy()
        sem10_h[start:end] = sem_hits_h[:, :10].mean(dim=1).cpu().numpy()
        valid_sem_h[start:end] = eval_has_dom[batch[:, 1]]

    all_ranks = np.concatenate([ranks_t, ranks_h]).astype(np.float64)
    mrr = float(np.mean(1.0 / all_ranks))
    hits1 = float(np.mean(all_ranks <= 1.0))
    hits3 = float(np.mean(all_ranks <= 3.0))
    hits10 = float(np.mean(all_ranks <= 10.0))

    # Sem@K averaged over all queries whose relation has ground-truth domain/range
    s1_vals = np.concatenate([sem1_t[valid_sem_t], sem1_h[valid_sem_h]])
    s3_vals = np.concatenate([sem3_t[valid_sem_t], sem3_h[valid_sem_h]])
    s10_vals = np.concatenate([sem10_t[valid_sem_t], sem10_h[valid_sem_h]])

    return RankingEvalResult(
        mrr=mrr,
        hits1=hits1,
        hits3=hits3,
        hits10=hits10,
        sem1=float(np.mean(s1_vals)) if len(s1_vals) else 0.0,
        sem3=float(np.mean(s3_vals)) if len(s3_vals) else 0.0,
        sem10=float(np.mean(s10_vals)) if len(s10_vals) else 0.0,
        ranks_tail=ranks_t,
        ranks_head=ranks_h,
        top10_tail=top10_t,
        top10_head=top10_h,
        sem10_tail=sem10_t,
        sem10_head=sem10_h,
    )


@torch.no_grad()
def evaluate_multiple_calibrators_shared(
    model: KGEModel,
    calibrators: List[BaseCalibrator],
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    triples: np.ndarray,
    batch_size: int = 128,
    device: str = "cuda",
) -> Dict[str, RankingEvalResult]:
    """Compute model.score_all_tails/heads ONCE per batch and evaluate all calibrators
    identically from the shared raw score matrices (5x-8x faster, bit-for-bit identical).
    """
    from calibrators import IsotonicCalibrator, PlattCalibrator, VanillaCalibrator

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    N = len(triples)

    eval_dom_ok, eval_ran_ok, eval_has_dom, eval_has_ran = ds.build_conformance_masks(use_eval_schema=True)
    eval_dom_ok_t = torch.as_tensor(eval_dom_ok, dtype=torch.bool, device=dev)
    eval_ran_ok_t = torch.as_tensor(eval_ran_ok, dtype=torch.bool, device=dev)

    vis_dom_ok, vis_ran_ok, _, _ = ds.build_conformance_masks(use_eval_schema=False)
    vis_dom_ok_t = torch.as_tensor(vis_dom_ok, dtype=torch.bool, device=dev)
    vis_ran_ok_t = torch.as_tensor(vis_ran_ok, dtype=torch.bool, device=dev)

    v_head_t = torch.as_tensor(store.v_head, dtype=torch.float16, device=dev)
    v_tail_t = torch.as_tensor(store.v_tail, dtype=torch.float16, device=dev)

    # Deduplicate rank-preserving calibrators (Vanilla, Platt, Isotonic produce identical rankings)
    rank_preserving = (VanillaCalibrator, PlattCalibrator, IsotonicCalibrator)
    unique_cals: List[BaseCalibrator] = []
    alias_to: Dict[str, str] = {}
    first_rp_name: Optional[str] = None
    for c in calibrators:
        if isinstance(c, rank_preserving):
            if first_rp_name is None:
                first_rp_name = c.name
                unique_cals.append(c)
            else:
                alias_to[c.name] = first_rp_name
        else:
            unique_cals.append(c)

    bufs = {}
    for c in unique_cals:
        bufs[c.name] = {
            "ranks_t": np.empty(N, dtype=np.int32),
            "ranks_h": np.empty(N, dtype=np.int32),
            "top10_t": np.empty((N, 10), dtype=np.int32),
            "top10_h": np.empty((N, 10), dtype=np.int32),
            "sem1_t": np.empty(N, dtype=np.float32),
            "sem3_t": np.empty(N, dtype=np.float32),
            "sem10_t": np.empty(N, dtype=np.float32),
            "sem1_h": np.empty(N, dtype=np.float32),
            "sem3_h": np.empty(N, dtype=np.float32),
            "sem10_h": np.empty(N, dtype=np.float32),
        }

    valid_sem_t = eval_has_ran[triples[:, 1]]
    valid_sem_h = eval_has_dom[triples[:, 1]]

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = triples[start:end]
        B = end - start
        ar_b = torch.arange(B, device=dev)

        hb = torch.as_tensor(batch[:, 0], dtype=torch.long, device=dev)
        rb = torch.as_tensor(batch[:, 1], dtype=torch.long, device=dev)
        tb = torch.as_tensor(batch[:, 2], dtype=torch.long, device=dev)

        # Precompute filtered entity indices ONCE for this batch
        filt_rows_t, filt_cols_t = [], []
        filt_rows_h, filt_cols_h = [], []
        for i in range(B):
            h_i, r_i, t_i = int(batch[i, 0]), int(batch[i, 1]), int(batch[i, 2])
            known_t = ds.all_true_hr.get((h_i, r_i))
            if known_t:
                for e in known_t:
                    if e != t_i:
                        filt_rows_t.append(i); filt_cols_t.append(e)
            known_h = ds.all_true_tr.get((t_i, r_i))
            if known_h:
                for e in known_h:
                    if e != h_i:
                        filt_rows_h.append(i); filt_cols_h.append(e)

        fr_t = torch.as_tensor(filt_rows_t, dtype=torch.long, device=dev) if filt_rows_t else None
        fc_t = torch.as_tensor(filt_cols_t, dtype=torch.long, device=dev) if filt_cols_t else None
        fr_h = torch.as_tensor(filt_rows_h, dtype=torch.long, device=dev) if filt_rows_h else None
        fc_h = torch.as_tensor(filt_cols_h, dtype=torch.long, device=dev) if filt_cols_h else None

        # Tail prediction scoring
        raw_t = model.score_all_tails(hb, rb)
        for c in unique_cals:
            b = bufs[c.name]
            adj_t = c.adjust_all_scores_gpu(raw_t, rb, True, v_tail_t, vis_dom_ok_t, vis_ran_ok_t).clone()
            target_s = adj_t[ar_b, tb].clone()
            if fr_t is not None:
                adj_t[fr_t, fc_t] = -1e9
            adj_t[ar_b, tb] = target_s
            gt = (adj_t > target_s.unsqueeze(1)).sum(dim=1)
            eq = (adj_t == target_s.unsqueeze(1)).sum(dim=1)
            b["ranks_t"][start:end] = (gt + 1 + (eq - 1) // 2).cpu().numpy()
            _, idx10 = torch.topk(adj_t, k=10, dim=1)
            b["top10_t"][start:end] = idx10.cpu().numpy()
            sh = eval_ran_ok_t[rb.unsqueeze(1), idx10].float()
            b["sem1_t"][start:end] = sh[:, :1].mean(dim=1).cpu().numpy()
            b["sem3_t"][start:end] = sh[:, :3].mean(dim=1).cpu().numpy()
            b["sem10_t"][start:end] = sh[:, :10].mean(dim=1).cpu().numpy()

        # Head prediction scoring
        raw_h = model.score_all_heads(rb, tb)
        for c in unique_cals:
            b = bufs[c.name]
            adj_h = c.adjust_all_scores_gpu(raw_h, rb, False, v_head_t, vis_dom_ok_t, vis_ran_ok_t).clone()
            target_s = adj_h[ar_b, hb].clone()
            if fr_h is not None:
                adj_h[fr_h, fc_h] = -1e9
            adj_h[ar_b, hb] = target_s
            gt = (adj_h > target_s.unsqueeze(1)).sum(dim=1)
            eq = (adj_h == target_s.unsqueeze(1)).sum(dim=1)
            b["ranks_h"][start:end] = (gt + 1 + (eq - 1) // 2).cpu().numpy()
            _, idx10 = torch.topk(adj_h, k=10, dim=1)
            b["top10_h"][start:end] = idx10.cpu().numpy()
            sh = eval_dom_ok_t[rb.unsqueeze(1), idx10].float()
            b["sem1_h"][start:end] = sh[:, :1].mean(dim=1).cpu().numpy()
            b["sem3_h"][start:end] = sh[:, :3].mean(dim=1).cpu().numpy()
            b["sem10_h"][start:end] = sh[:, :10].mean(dim=1).cpu().numpy()

    out: Dict[str, RankingEvalResult] = {}
    for c in unique_cals:
        b = bufs[c.name]
        all_ranks = np.concatenate([b["ranks_t"], b["ranks_h"]]).astype(np.float64)
        s1_vals = np.concatenate([b["sem1_t"][valid_sem_t], b["sem1_h"][valid_sem_h]])
        s3_vals = np.concatenate([b["sem3_t"][valid_sem_t], b["sem3_h"][valid_sem_h]])
        s10_vals = np.concatenate([b["sem10_t"][valid_sem_t], b["sem10_h"][valid_sem_h]])
        out[c.name] = RankingEvalResult(
            mrr=float(np.mean(1.0 / all_ranks)),
            hits1=float(np.mean(all_ranks <= 1.0)),
            hits3=float(np.mean(all_ranks <= 3.0)),
            hits10=float(np.mean(all_ranks <= 10.0)),
            sem1=float(np.mean(s1_vals)) if len(s1_vals) else 0.0,
            sem3=float(np.mean(s3_vals)) if len(s3_vals) else 0.0,
            sem10=float(np.mean(s10_vals)) if len(s10_vals) else 0.0,
            ranks_tail=b["ranks_t"],
            ranks_head=b["ranks_h"],
            top10_tail=b["top10_t"],
            top10_head=b["top10_h"],
            sem10_tail=b["sem10_t"],
            sem10_head=b["sem10_h"],
        )

    for alias_name, src_name in alias_to.items():
        out[alias_name] = out[src_name]
    return out


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, sample_weight: Optional[np.ndarray] = None) -> float:
    """Expected Calibration Error with equal-width bins."""
    probs = np.clip(probs, 0.0, 1.0)
    if sample_weight is None:
        sample_weight = np.ones_like(probs, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total_w = float(sample_weight.sum())
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bins[i]) & (probs <= bins[i + 1])
        else:
            mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.any():
            w_bin = sample_weight[mask]
            ws = float(w_bin.sum())
            acc = float(np.sum(w_bin * labels[mask]) / ws)
            conf = float(np.sum(w_bin * probs[mask]) / ws)
            ece += (ws / total_w) * abs(acc - conf)
    return float(ece)


def evaluate_calibration(probs: np.ndarray, batch: CalibBatch) -> Dict[str, float]:
    """Compute ECE, Brier, NLL, AUROC on:
      - full mixed test set (balanced 1:1 via sample weights)
      - uniform-negative subset (standard CWA)
      - hard-negative subset (realistic OWA-like)
    """
    y = batch.labels.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)

    def _metrics_for_mask(mask: np.ndarray, prefix: str) -> Dict[str, float]:
        ym = y[mask]
        pm = p[mask]
        n_pos = float((ym == 1).sum())
        n_neg = float((ym == 0).sum())
        sw = np.where(ym > 0.5, 1.0, n_pos / max(1.0, n_neg))
        ece = compute_ece(pm, ym, n_bins=15, sample_weight=sw)
        brier = float(np.sum(sw * (pm - ym) ** 2) / np.sum(sw))
        nll = float(-np.sum(sw * (ym * np.log(pm) + (1.0 - ym) * np.log(1.0 - pm))) / np.sum(sw))
        auroc = float(roc_auc_score(ym, pm)) if len(np.unique(ym)) > 1 else 0.5
        return {
            f"{prefix}ece": ece,
            f"{prefix}brier": brier,
            f"{prefix}nll": nll,
            f"{prefix}auroc": auroc,
        }

    out = {}
    out.update(_metrics_for_mask(np.ones(len(y), dtype=bool), ""))
    unif_mask = (batch.neg_type == 0) | (batch.neg_type == 1)
    if (batch.neg_type == 1).any():
        out.update(_metrics_for_mask(unif_mask, "unif_"))
    hard_mask = (batch.neg_type == 0) | (batch.neg_type == 2)
    if (batch.neg_type == 2).any():
        out.update(_metrics_for_mask(hard_mask, "hard_"))
    return out


def _rbo_at_k(list1: np.ndarray, list2: np.ndarray, p: float = 0.9) -> float:
    """Rank-Biased Overlap (Webber et al., 2010) truncated at K=len(list1), normalized to [0, 1]."""
    k = len(list1)
    s1 = set()
    s2 = set()
    summ = 0.0
    norm = 0.0
    pw = 1.0
    for d in range(1, k + 1):
        s1.add(int(list1[d - 1]))
        s2.add(int(list2[d - 1]))
        overlap = len(s1 & s2) / float(d)
        summ += pw * overlap
        norm += pw
        pw *= p
    return summ / norm


def compute_cross_seed_stability(results: List[RankingEvalResult]) -> Dict[str, float]:
    """Compute cross-seed prediction stability across S >= 2 independent training seeds
    (directly addressing Meroue, Gandon & Monnin, ESWC 2026).

    Metrics:
      - jaccard@1, jaccard@3, jaccard@10 : mean pairwise Jaccard overlap of top-K predictions
      - rbo@10                           : mean pairwise Rank-Biased Overlap (p=0.9)
      - rr_std                           : mean per-query std of Reciprocal Rank across seeds
      - log_rank_std                     : mean per-query std of log2(rank) across seeds
    """
    S = len(results)
    if S < 2:
        return {"jaccard1": 1.0, "jaccard3": 1.0, "jaccard10": 1.0, "rbo10": 1.0, "rr_std": 0.0, "log_rank_std": 0.0}

    # Stack (S, 2*N, 10) top-10 lists and (S, 2*N) ranks
    top10_all = np.stack(
        [np.concatenate([r.top10_tail, r.top10_head], axis=0) for r in results],
        axis=0,
    )  # (S, Q, 10)
    ranks_all = np.stack(
        [np.concatenate([r.ranks_tail, r.ranks_head], axis=0) for r in results],
        axis=0,
    ).astype(np.float64)  # (S, Q)

    Q = top10_all.shape[1]
    # Subsample up to 4000 queries deterministically for fast RBO on huge test sets (exact for <=4000)
    if Q > 4000:
        rng = np.random.default_rng(42)
        q_idx = rng.choice(Q, size=4000, replace=False)
        top10_sub = top10_all[:, q_idx, :]
    else:
        top10_sub = top10_all

    j1_list, j3_list, j10_list, rbo_list = [], [], [], []
    Qs = top10_sub.shape[1]

    for i in range(S):
        for j in range(i + 1, S):
            a = top10_sub[i]
            b = top10_sub[j]
            # Jaccard@1 is exact top-1 agreement
            j1_list.append(float(np.mean(a[:, 0] == b[:, 0])))
            # Vectorized-ish loop over Qs for @3, @10, RBO
            j3_sum = 0.0
            j10_sum = 0.0
            rbo_sum = 0.0
            for q in range(Qs):
                s3a, s3b = set(a[q, :3].tolist()), set(b[q, :3].tolist())
                j3_sum += len(s3a & s3b) / float(len(s3a | s3b))
                s10a, s10b = set(a[q].tolist()), set(b[q].tolist())
                j10_sum += len(s10a & s10b) / float(len(s10a | s10b))
                rbo_sum += _rbo_at_k(a[q], b[q], p=0.9)
            j3_list.append(j3_sum / Qs)
            j10_list.append(j10_sum / Qs)
            rbo_list.append(rbo_sum / Qs)

    rr_std = float(np.mean(np.std(1.0 / ranks_all, axis=0)))
    log_rank_std = float(np.mean(np.std(np.log2(ranks_all), axis=0)))

    return {
        "jaccard1": float(np.mean(j1_list)),
        "jaccard3": float(np.mean(j3_list)),
        "jaccard10": float(np.mean(j10_list)),
        "rbo10": float(np.mean(rbo_list)),
        "rr_std": rr_std,
        "log_rank_std": log_rank_std,
    }


def paired_significance_test(res_ours: RankingEvalResult, res_base: RankingEvalResult) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test on per-query Reciprocal Rank & Sem@10."""
    rr_a = np.concatenate([1.0 / res_ours.ranks_tail, 1.0 / res_ours.ranks_head])
    rr_b = np.concatenate([1.0 / res_base.ranks_tail, 1.0 / res_base.ranks_head])
    diff_rr = rr_a - rr_b
    if np.all(diff_rr == 0):
        p_rr = 1.0
    else:
        _, p_rr = stats.wilcoxon(diff_rr)

    sem_a = np.concatenate([res_ours.sem10_tail, res_ours.sem10_head])
    sem_b = np.concatenate([res_base.sem10_tail, res_base.sem10_head])
    diff_sem = sem_a - sem_b
    if np.all(diff_sem == 0):
        p_sem = 1.0
    else:
        _, p_sem = stats.wilcoxon(diff_sem)

    return {"wilcoxon_p_mrr": float(p_rr), "wilcoxon_p_sem10": float(p_sem)}
