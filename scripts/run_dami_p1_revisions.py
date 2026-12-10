"""DAMI P0/P1 Rigorous Revision Experiments (reusing all saved checkpoints!).

Covers ALL high-ROI P0 & P1 items from the external audit:
  1. 4-Stage Standardization & EB Shrinkage Ablation:
       (a) Global Z-score + Global Cal
       (b) Raw Relation Z-score (no EB shrinkage) + Rel Cal
       (c) EB Relation Z-score (shrink_k=20) + Rel Cal (= Rel-Platt)
       (d) EB Relation Z-score + SHACL-Cal (Full)
     on FB15k187, NELL-995+, and NELL-Mask (ComplEx & RotatE).
  2. Statistical Rule Compensation Baseline (Stat-Rule / Freq-Prior):
     Uses the EXACT same training-graph empirical class-frequency & property co-occurrence
     signals as a simple additive log-prior reranker (no one-sided SHACL hinge, no Lagrangian
     dual optimization, no Stage-2 temperature calibration) on NELL-Mask, NELL-995+, DB100k+.
  3. Cross-KG Schema-Masking Stress Test on Yago14k (0%->90% entity type drop & 0%->100% rel drop).
  4. Continuous Constraint-Strength Pareto Frontier Sweep:
     Sweeps HardFilter soft-penalty strength tau in {0, 0.5, 1, 2, 4, 8, 16, 1e4}
     and SHACL-Cal penalty multiplier scale s in {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
     on NELL-Mask and DB100k+ -> true MRR-Sem@10 & Sem@10-ECE continuous Pareto curves!
  5. Sensitivity to kappa_lift and kappa_pmi on NELL-Mask.
  6. DB100k+ Sampling Audit: 3 independent random 10,000-triple subsets vs. first-10,000 prefix
     to rule out any prefix-ordering bias!
  7. Selective Prediction Prior-Ratio Sensitivity (pos:neg = 1:1, 1:4, 1:9) on NELL-Mask & DB100k+.
  8. 5-Seed Stability Expansion (seeds 42, 101, 202, 303, 404 -> 10 seed pairs + 95% CI!)
     on Yago14k, FB15k187, NELL-995+, and NELL-Mask across all 4 backbones!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from datasets import SchemaKGDataset, load_dataset, make_masked_schema_variant
from kge_models import KGEModel, train_kge_model
from shacl_engine import CONSTRAINT_NAMES, SHACLViolationStore, extract_shacl_violations
from calibrators import (
    BaseCalibrator,
    CalibBatch,
    HardTypeFilterCalibrator,
    PlattCalibrator,
    SHACLCal,
    VanillaCalibrator,
    _compute_rel_score_stats,
    build_calibration_batch,
)
from metrics import (
    RankingEvalResult,
    compute_cross_seed_stability,
    evaluate_calibration,
    evaluate_multiple_calibrators_shared,
)

CKPT_DIR = os.path.join(ROOT, "checkpoints")
RES_DIR = os.path.join(ROOT, "results")

MODEL_HP = {
    "TransE":   {"lr": 2.0e-3, "reg": 0.0,  "gamma": 9.0},
    "DistMult": {"lr": 5.0e-3, "reg": 5e-4, "gamma": 9.0},
    "ComplEx":  {"lr": 5.0e-3, "reg": 5e-4, "gamma": 9.0},
    "RotatE":   {"lr": 2.0e-3, "reg": 0.0,  "gamma": 9.0},
}


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def get_or_train(ds: SchemaKGDataset, model_name: str, seed: int, device: str = "cuda") -> KGEModel:
    base_name = "NELL-995+" if ds.name == "NELL-995+_10_30_10" else ds.name
    sub_dir = os.path.join(CKPT_DIR, base_name)
    os.makedirs(sub_dir, exist_ok=True)
    ckpt_path = os.path.join(sub_dir, f"{model_name}_seed{seed}_vanilla.pt")
    hp = MODEL_HP[model_name]
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    if os.path.exists(ckpt_path):
        model = KGEModel(model_name, ds.num_entities, ds.num_relations, dim=200, gamma=hp["gamma"]).to(dev)
        state = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(state["state_dict"])
        model.eval()
        return model

    cfg_map = {
        "Yago14k":   (100, 1024, 64),
        "FB15k187":  (45,  4096, 64),
        "NELL-995+": (40,  4096, 32),
        "DB100k+":   (30,  8192, 32),
    }
    epochs, bs, n_neg = cfg_map[base_name]
    t0 = time.time()
    model = train_kge_model(
        model_name, ds.train, ds.num_entities, ds.num_relations,
        seed=seed, dim=200, epochs=epochs, batch_size=bs, num_neg=n_neg,
        lr=hp["lr"], reg_weight=hp["reg"], gamma=hp["gamma"], sem_loss=False, device=device,
    )
    dt = time.time() - t0
    tmp = ckpt_path + ".tmp"
    torch.save({"state_dict": model.state_dict(), "train_time": dt}, tmp)
    os.replace(tmp, ckpt_path)
    return model


# Auxiliary calibrators for normalization and statistical-rule ablations
class RawRelPlattCalibrator(PlattCalibrator):
    """Relation-aware Platt with RAW unshrunk per-relation Z-score (shrink_k=0) and zero shrinkage."""

    def __init__(self):
        super().__init__(relation_aware=True)
        self.name = "RawRel-Z"

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore):
        R = ds.num_relations
        self.r_mean, self.r_std = _compute_rel_score_stats(val_batch.triples, val_batch.raw_scores, R, shrink_k=0.0)
        y = torch.as_tensor(val_batch.labels, dtype=torch.float32)
        n_pos, n_neg = float((y == 1).sum()), float((y == 0).sum())
        w_sample = torch.where(y > 0.5, torch.full_like(y, 1.0), torch.full_like(y, n_pos / max(1.0, n_neg)))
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
            logits = F.softplus(a0 + da[rels]) * s_norm + (b0 + db[rels])
            bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w_sample).mean()
            bce.backward()
            opt.step()
        self.alpha_r = F.softplus(a0 + da).detach().numpy().astype(np.float32)
        self.beta_r = (b0 + db).detach().numpy().astype(np.float32)
        return self


class StatRuleHeuristicCalibrator(BaseCalibrator):
    """Simple Statistical Rule / Empirical Type-Frequency Compensation Baseline (Stat-Rule).

    Uses the EXACT same training-graph empirical class-frequency prior P(c | r, pos) and
    property-frequency co-occurrence as an additive two-sided log-prior score + Platt calibration,
    WITHOUT one-sided SHACL violation energies, WITHOUT Lagrangian dual optimization, and
    WITHOUT Stage-2 temperature rescaling.
    """
    name = "Stat-Rule"

    def __init__(self, weight: float = 0.5):
        self.weight = weight
        self.prior_h: np.ndarray = None
        self.prior_t: np.ndarray = None
        self.a = 1.0
        self.b = 0.0
        self.g_mean = 0.0
        self.g_std = 1.0
        self._gpu_cache: Dict[str, torch.Tensor] = {}

    def _build_stat_priors(self, ds: SchemaKGDataset) -> None:
        E, R = ds.num_entities, ds.num_relations
        # Empirical relation-entity type frequency log-prior: mean log P(c | r, pos) over entity's classes
        all_cids = sorted({c for cs in ds.ent_types.values() for c in cs})
        cid2i = {c: i for i, c in enumerate(all_cids)}
        C = len(all_cids)
        ent_c = [[] for _ in range(E)]
        cls_e = [[] for _ in range(C)]
        for e, cs in ds.ent_types.items():
            if 0 <= e < E:
                for c in cs:
                    if c in cid2i:
                        ci = cid2i[c]
                        ent_c[e].append(ci)
                        cls_e[ci].append(e)

        rel_h = [set() for _ in range(R)]
        rel_t = [set() for _ in range(R)]
        for h, r, t in ds.train:
            rel_h[int(r)].add(int(h))
            rel_t[int(r)].add(int(t))

        self.prior_h = np.zeros((R, E), dtype=np.float16)
        self.prior_t = np.zeros((R, E), dtype=np.float16)

        if C > 0:
            for r in range(R):
                for ents_r, tgt in ((rel_h[r], self.prior_h), (rel_t[r], self.prior_t)):
                    cnt = np.zeros(C, dtype=np.float64)
                    n_t = 0
                    for e in ents_r:
                        if ent_c[e]:
                            n_t += 1
                            for ci in ent_c[e]:
                                cnt[ci] += 1.0
                    if n_t == 0:
                        continue
                    probs = (cnt + 1.0) / (n_t + C)
                    logp = np.log(probs)
                    best = np.full(E, float(np.log(1.0 / (n_t + C))), dtype=np.float32)
                    for ci in range(C):
                        if cls_e[ci]:
                            np.maximum.at(best, cls_e[ci], float(logp[ci]))
                    # Standardize per row to comparable z-scale
                    mu, sd = float(best.mean()), float(max(best.std(), 1e-4))
                    tgt[r] = np.clip((best - mu) / sd, -4.0, 4.0).astype(np.float16)

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore):
        self._build_stat_priors(ds)
        self.g_mean = float(val_batch.raw_scores.mean())
        self.g_std = float(max(val_batch.raw_scores.std(), 1e-4))

        # Fit 1 scalar weight w_stat + Platt (a, b) via BCE on validation
        rels = val_batch.triples[:, 1]
        stat_s = np.where(
            val_batch.is_tail,
            self.prior_t[rels, val_batch.triples[:, 2]],
            self.prior_h[rels, val_batch.triples[:, 0]],
        ).astype(np.float32)
        s_norm = torch.as_tensor((val_batch.raw_scores - self.g_mean) / self.g_std, dtype=torch.float32)
        st_t = torch.as_tensor(stat_s, dtype=torch.float32)
        y = torch.as_tensor(val_batch.labels, dtype=torch.float32)
        n_pos, n_neg = float((y == 1).sum()), float((y == 0).sum())
        sw = torch.where(y > 0.5, torch.full_like(y, 1.0), torch.full_like(y, n_pos / max(1.0, n_neg)))

        log_a = nn.Parameter(torch.tensor(0.5))
        log_w = nn.Parameter(torch.tensor(0.0))
        b = nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.LBFGS([log_a, log_w, b], lr=0.5, max_iter=100)

        def closure():
            opt.zero_grad()
            logits = F.softplus(log_a) * s_norm + F.softplus(log_w) * st_t + b
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * sw).mean()
            loss.backward()
            return loss

        opt.step(closure)
        self.a = float(F.softplus(log_a).item())
        self.weight = float(F.softplus(log_w).item())
        self.b = float(b.item())
        self._gpu_cache.clear()
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        rels = batch.triples[:, 1]
        stat_s = np.where(
            batch.is_tail,
            self.prior_t[rels, batch.triples[:, 2]],
            self.prior_h[rels, batch.triples[:, 0]],
        ).astype(np.float32)
        s_norm = (batch.raw_scores - self.g_mean) / self.g_std
        logits = np.clip(self.a * s_norm + self.weight * stat_s + self.b, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def adjust_all_scores_gpu(self, raw_scores, rel_ids, is_tail, v_tensor, dom_ok_t=None, ran_ok_t=None):
        dev = raw_scores.device
        key = ("t" if is_tail else "h") + str(dev)
        if key not in self._gpu_cache:
            arr = self.prior_t if is_tail else self.prior_h
            self._gpu_cache[key] = torch.as_tensor(arr, dtype=torch.float16, device=dev)
        s_norm = (raw_scores - self.g_mean) / self.g_std
        return self.a * s_norm + self.weight * self._gpu_cache[key][rel_ids].float() + self.b


class SoftHardFilter(BaseCalibrator):
    """Parameterized HardFilter with tunable penalty tau >= 0 for continuous Pareto frontier."""

    def __init__(self, tau: float):
        self.tau = tau
        self.name = f"Hard_tau{tau}"
        self.platt = PlattCalibrator(False)
        self.dom_ok = None
        self.ran_ok = None

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore):
        self.dom_ok, self.ran_ok, _, _ = ds.build_conformance_masks(use_eval_schema=False)
        self.platt.fit(val_batch, ds, store)
        return self

    def predict_proba_batch(self, batch: CalibBatch) -> np.ndarray:
        rels = batch.triples[:, 1]
        s_norm = (batch.raw_scores - self.platt.r_mean[rels]) / self.platt.r_std[rels]
        logits = self.platt.alpha_r[rels] * s_norm + self.platt.beta_r[rels]
        ok = np.where(batch.is_tail, self.ran_ok[rels, batch.triples[:, 2]], self.dom_ok[rels, batch.triples[:, 0]])
        logits = np.where(ok, logits, logits - self.tau)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def adjust_all_scores_gpu(self, raw_scores, rel_ids, is_tail, v_tensor, dom_ok_t=None, ran_ok_t=None):
        mask = ran_ok_t[rel_ids] if is_tail else dom_ok_t[rel_ids]
        g_mean = float(self.platt.r_mean[0])
        g_std = float(self.platt.r_std[0])
        a0 = float(self.platt.alpha_r[0])
        b0 = float(self.platt.beta_r[0])
        logits = a0 * ((raw_scores - g_mean) / g_std) + b0
        return torch.where(mask, logits, logits - self.tau)


class ScaledSHACLCal(SHACLCal):
    """SHACL-Cal with post-fit multiplier scale factor s >= 0 (re-temperature-scaled in Stage 2)
    to sweep the continuous accuracy-semantics-calibration Pareto frontier."""

    def __init__(self, scale: float):
        super().__init__(name=f"SHACL_s{scale}")
        self.scale = scale

    def fit(self, val_batch: CalibBatch, ds: SchemaKGDataset, store: SHACLViolationStore):
        super().fit(val_batch, ds, store)
        self.lambdas = (self.lambdas * self.scale).astype(np.float32)
        # Refit Stage-2 temperature scaling for scaled multipliers
        rels = val_batch.triples[:, 1]
        s_norm = (val_batch.raw_scores - self.r_mean[rels]) / self.r_std[rels]
        z_rank = torch.as_tensor(self.alpha_r[rels] * s_norm + self.beta_r[rels] - (val_batch.v_feats @ self.lambdas), dtype=torch.float32)
        y = torch.as_tensor(val_batch.labels, dtype=torch.float32)
        n_pos, n_neg = float((y == 1).sum()), float((y == 0).sum())
        w = torch.where(y > 0.5, torch.full_like(y, 1.0), torch.full_like(y, n_pos / max(1.0, n_neg)))
        log_t = nn.Parameter(torch.tensor(0.0))
        c_p = nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.LBFGS([log_t, c_p], lr=0.5, max_iter=100)

        def closure():
            opt.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(F.softplus(log_t) * z_rank + c_p, y, reduction="none") * w).mean()
            loss.backward()
            return loss

        opt.step(closure)
        inv_t = float(F.softplus(log_t).item())
        c_val = float(c_p.item())
        self.alpha_r = (self.alpha_r * inv_t).astype(np.float32)
        self.beta_r = (self.beta_r * inv_t + c_val).astype(np.float32)
        self.lambdas = (self.lambdas * inv_t).astype(np.float32)
        self._gpu_cache.clear()
        return self


# Part 1: Post-hoc baseline, stress-test, Pareto, and sensitivity studies
def run_zero_retraining_studies():
    out_path = os.path.join(RES_DIR, "dami_p1_studies.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}

    # 1. 4-Stage Normalization Ablation + Stat-Rule Baseline
    if "norm_and_statrule" not in res:
        print("\n=== [P1-1 & P1-2] 4-Stage Norm Ablation + Stat-Rule Baseline ===", flush=True)
        ns_res = {}
        for ds_name in ["FB15k187", "NELL-995+", "NELL-995+_10_30_10", "DB100k+"]:
            gc.collect(); torch.cuda.empty_cache()
            ds = load_dataset(ds_name)
            store = extract_shacl_violations(ds)
            ns_res[ds_name] = {}
            val_tr = ds.valid[:8000] if len(ds.valid) > 8000 else ds.valid
            test_tr = ds.test[:10000] if len(ds.test) > 10000 else ds.test
            bs = 128 if ds.num_entities > 50000 else 256

            for m_name in ["ComplEx", "RotatE"]:
                model = get_or_train(ds, m_name, 42)
                val_b = build_calibration_batch(model, ds, store, val_tr, 2, 2, seed=42)
                test_b = build_calibration_batch(model, ds, store, test_tr, 2, 2, seed=1041)
                cals = [
                    PlattCalibrator(False),          # Stage 1: Global Z + Global Cal
                    RawRelPlattCalibrator(),         # Stage 2: Raw Rel Z (no EB) + Rel Cal
                    PlattCalibrator(True),           # Stage 3: EB Rel Z + Rel Cal (Rel-Platt)
                    StatRuleHeuristicCalibrator(),   # Statistical Rule Heuristic Baseline
                    HardTypeFilterCalibrator(),
                    SHACLCal("SHACL-Cal"),           # Stage 4: EB Rel Z + SHACL-Cal
                ]
                for c in cals:
                    c.fit(val_b, ds, store)
                rks = evaluate_multiple_calibrators_shared(model, cals, ds, store, test_tr, batch_size=bs)
                ns_res[ds_name][m_name] = {}
                for c in cals:
                    cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                    rk = rks[c.name]
                    ns_res[ds_name][m_name][c.name] = {
                        "mrr": rk.mrr, "sem10": rk.sem10, "ece": cb["ece"], "nll": cb["nll"], "auroc": cb["auroc"]
                    }
                print(f"  [{ds_name} | {m_name}] Stat-Rule(MRR={ns_res[ds_name][m_name]['Stat-Rule']['mrr']:.4f},S10={ns_res[ds_name][m_name]['Stat-Rule']['sem10']:.4f},AUC={ns_res[ds_name][m_name]['Stat-Rule']['auroc']:.4f}) vs SHACL(MRR={ns_res[ds_name][m_name]['SHACL-Cal']['mrr']:.4f},S10={ns_res[ds_name][m_name]['SHACL-Cal']['sem10']:.4f},AUC={ns_res[ds_name][m_name]['SHACL-Cal']['auroc']:.4f})", flush=True)
        res["norm_and_statrule"] = ns_res
        save_json(out_path, res)

    # 2. Cross-KG Schema-Masking Stress Test on Yago14k
    if "yago_stress" not in res:
        print("\n=== [P1-3] Cross-KG Schema-Masking Stress Test on Yago14k ===", flush=True)
        base_y = load_dataset("Yago14k")
        ys = {"entity_type_drop": {}, "rel_sig_drop": {}}
        for kind, rates in [("entity_type_drop", [0.0, 0.25, 0.5, 0.75, 0.9]), ("rel_sig_drop", [0.0, 0.25, 0.5, 0.75, 1.0])]:
            for rate in rates:
                et_r = rate if kind == "entity_type_drop" else 0.0
                rs_r = rate if kind == "rel_sig_drop" else 0.0
                ds_m = make_masked_schema_variant(base_y, entity_type_drop_rate=et_r, rel_sig_drop_rate=rs_r, seed=42)
                st_m = extract_shacl_violations(ds_m)
                key = str(int(rate * 100))
                ys[kind][key] = {}
                for m_name in ["ComplEx", "RotatE"]:
                    model = get_or_train(base_y, m_name, 42)
                    val_b = build_calibration_batch(model, ds_m, st_m, ds_m.valid, 2, 2, seed=42)
                    test_b = build_calibration_batch(model, ds_m, st_m, ds_m.test, 2, 2, seed=1041)
                    cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
                    for c in cals:
                        c.fit(val_b, ds_m, st_m)
                    rks = evaluate_multiple_calibrators_shared(model, cals, ds_m, st_m, ds_m.test, batch_size=256)
                    ys[kind][key][m_name] = {}
                    for c in cals:
                        cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                        ys[kind][key][m_name][c.name] = {"mrr": rks[c.name].mrr, "sem10": rks[c.name].sem10, "nll": cb["nll"], "ece": cb["ece"]}
                print(f"  [Yago14k {kind}={key}%] Hard(MRR={np.mean([ys[kind][key][m]['HardFilter']['mrr'] for m in ['ComplEx','RotatE']]):.4f},S10={np.mean([ys[kind][key][m]['HardFilter']['sem10'] for m in ['ComplEx','RotatE']]):.4f},NLL={np.mean([ys[kind][key][m]['HardFilter']['nll'] for m in ['ComplEx','RotatE']]):.4f}) | SHACL(MRR={np.mean([ys[kind][key][m]['SHACL-Cal']['mrr'] for m in ['ComplEx','RotatE']]):.4f},S10={np.mean([ys[kind][key][m]['SHACL-Cal']['sem10'] for m in ['ComplEx','RotatE']]):.4f},NLL={np.mean([ys[kind][key][m]['SHACL-Cal']['nll'] for m in ['ComplEx','RotatE']]):.4f})", flush=True)
        res["yago_stress"] = ys
        save_json(out_path, res)

    # 3. Continuous Pareto Frontier Sweep (HardFilter tau vs. SHACL-Cal scale) on NELL-Mask & DB100k+
    if "pareto_sweep" not in res:
        print("\n=== [P1-4] Continuous Pareto Frontier Sweep ===", flush=True)
        ps = {}
        taus = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e4]
        scales = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
        for ds_name in ["NELL-995+_10_30_10", "DB100k+"]:
            gc.collect(); torch.cuda.empty_cache()
            ds = load_dataset(ds_name)
            store = extract_shacl_violations(ds)
            val_tr = ds.valid[:8000] if len(ds.valid) > 8000 else ds.valid
            test_tr = ds.test[:10000] if len(ds.test) > 10000 else ds.test
            ps[ds_name] = {"hard_curve": [], "shacl_curve": []}
            model = get_or_train(ds, "ComplEx", 42)
            val_b = build_calibration_batch(model, ds, store, val_tr, 2, 2, seed=42)
            test_b = build_calibration_batch(model, ds, store, test_tr, 2, 2, seed=1041)

            cals_h = [SoftHardFilter(t).fit(val_b, ds, store) for t in taus]
            cals_s = [ScaledSHACLCal(s).fit(val_b, ds, store) for s in scales]
            rks = evaluate_multiple_calibrators_shared(model, cals_h + cals_s, ds, store, test_tr, batch_size=128)
            for t, c in zip(taus, cals_h):
                cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                ps[ds_name]["hard_curve"].append({"param": t, "mrr": rks[c.name].mrr, "sem10": rks[c.name].sem10, "ece": cb["ece"], "nll": cb["nll"]})
            for s, c in zip(scales, cals_s):
                cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                ps[ds_name]["shacl_curve"].append({"param": s, "mrr": rks[c.name].mrr, "sem10": rks[c.name].sem10, "ece": cb["ece"], "nll": cb["nll"]})
            print(f"  [{ds_name}] Pareto sweep done: Hard max MRR={max(x['mrr'] for x in ps[ds_name]['hard_curve']):.4f}, SHACL max MRR={max(x['mrr'] for x in ps[ds_name]['shacl_curve']):.4f}", flush=True)
        res["pareto_sweep"] = ps
        save_json(out_path, res)

    # 4. kappa_lift & kappa_pmi sensitivity on NELL-Mask
    if "kappa_sensitivity" not in res:
        print("\n=== [P1-5] kappa_lift and kappa_pmi Sensitivity on NELL-Mask ===", flush=True)
        ds = load_dataset("NELL-995+_10_30_10")
        ks = {"kappa_lift": {}, "kappa_pmi": {}}
        model_c = get_or_train(ds, "ComplEx", 42)
        model_r = get_or_train(ds, "RotatE", 42)
        for param_name, grid in [("kappa_lift", [0.5, 1.0, 2.0, 4.0, 8.0]), ("kappa_pmi", [0.5, 1.0, 1.5, 3.0, 6.0])]:
            for val in grid:
                kw = {"lift_scale": val} if param_name == "kappa_lift" else {"pmi_scale": val}
                st = extract_shacl_violations(ds, **kw)
                ks[param_name][str(val)] = {}
                for m_name, model in [("ComplEx", model_c), ("RotatE", model_r)]:
                    vb = build_calibration_batch(model, ds, st, ds.valid, 2, 2, seed=42)
                    tb = build_calibration_batch(model, ds, st, ds.test, 2, 2, seed=1041)
                    cal = SHACLCal("SHACL-Cal").fit(vb, ds, st)
                    rk = evaluate_multiple_calibrators_shared(model, [cal], ds, st, ds.test, batch_size=128)["SHACL-Cal"]
                    cb = evaluate_calibration(cal.predict_proba_batch(tb), tb)
                    ks[param_name][str(val)][m_name] = {"mrr": rk.mrr, "sem10": rk.sem10, "ece": cb["ece"], "nll": cb["nll"]}
            print(f"  {param_name} done: { {k: round(np.mean([v[m]['mrr'] for m in ['ComplEx','RotatE']]), 4) for k, v in ks[param_name].items()} }", flush=True)
        res["kappa_sensitivity"] = ks
        save_json(out_path, res)

    # 5. DB100k+ Sampling Audit (3 random 10k subsets vs. prefix 10k)
    if "db100k_sampling_audit" not in res:
        print("\n=== [P0-3] DB100k+ 3 Random 10,000-Subset Sampling Audit ===", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        ds = load_dataset("DB100k+")
        store = extract_shacl_violations(ds)
        model = get_or_train(ds, "ComplEx", 42)
        val_b = build_calibration_batch(model, ds, store, ds.valid[:8000], 2, 2, seed=42)
        cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
        for c in cals:
            c.fit(val_b, ds, store)
        audit = {}
        for tag, seed_sub in [("prefix_10k", None), ("rand_10k_a", 11), ("rand_10k_b", 22), ("rand_10k_c", 33)]:
            if seed_sub is None:
                sub = ds.test[:10000]
            else:
                rng = np.random.default_rng(seed_sub)
                sub = ds.test[rng.choice(len(ds.test), size=10000, replace=False)]
            rks = evaluate_multiple_calibrators_shared(model, cals, ds, store, sub, batch_size=128)
            audit[tag] = {c.name: {"mrr": rks[c.name].mrr, "sem10": rks[c.name].sem10} for c in cals}
            print(f"  [DB100k+ {tag}] Van={audit[tag]['Vanilla']['mrr']:.4f}, Hard={audit[tag]['HardFilter']['mrr']:.4f}, SHACL={audit[tag]['SHACL-Cal']['mrr']:.4f}", flush=True)
        res["db100k_sampling_audit"] = audit
        save_json(out_path, res)

    # 6. Selective Prediction Prior-Ratio Sensitivity (pos:neg = 1:1, 1:4, 1:9)
    if "selective_prior_sensitivity" not in res:
        print("\n=== [P0-4] Selective Prediction Prior-Ratio Sensitivity (1:1, 1:4, 1:9) ===", flush=True)
        sp = {}
        for ds_name in ["NELL-995+_10_30_10", "DB100k+"]:
            gc.collect(); torch.cuda.empty_cache()
            ds = load_dataset(ds_name)
            store = extract_shacl_violations(ds)
            model = get_or_train(ds, "ComplEx", 42)
            val_tr = ds.valid[:8000] if len(ds.valid) > 8000 else ds.valid
            test_tr = ds.test[:4000]
            val_b = build_calibration_batch(model, ds, store, val_tr, 2, 2, seed=42)
            # Build 1:10 negative pool (5 uniform + 5 hard) so we can subsample 1:1, 1:4, 1:9 cleanly
            test_b = build_calibration_batch(model, ds, store, test_tr, 5, 5, seed=2026)
            cals = [PlattCalibrator(True), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
            for c in cals:
                c.fit(val_b, ds, store)
            probs_map = {c.name: c.predict_proba_batch(test_b) for c in cals}
            pos_idx = np.where(test_b.labels > 0.5)[0]
            neg_idx = np.where(test_b.labels <= 0.5)[0]
            sp[ds_name] = {}
            for ratio in [1, 4, 9]:
                rng = np.random.default_rng(42 + ratio)
                sel_neg = rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * ratio), replace=False)
                idx = np.concatenate([pos_idx, sel_neg])
                y = test_b.labels[idx]
                sp[ds_name][f"1:{ratio}"] = {}
                for cname, pr in probs_map.items():
                    p = pr[idx]
                    order = np.argsort(-p)
                    ys = y[order]
                    ranks = np.arange(1, len(ys) + 1, dtype=np.float64)
                    precs = np.cumsum(ys) / ranks
                    risks = 1.0 - precs
                    covs = ranks / len(ys)
                    m = covs >= 0.05
                    aurc = float(np.trapezoid(risks[m], covs[m]) / 0.95)
                    p20 = float(precs[int(round(0.20 * len(ys))) - 1])
                    p50 = float(precs[int(round(0.50 * len(ys))) - 1])
                    sp[ds_name][f"1:{ratio}"][cname] = {"aurc": aurc, "prec_at_20": p20, "prec_at_50": p50}
                print(f"  [{ds_name} prior 1:{ratio}] AURC: RelP={sp[ds_name][f'1:{ratio}']['Rel-Platt']['aurc']:.4f}, Hard={sp[ds_name][f'1:{ratio}']['HardFilter']['aurc']:.4f}, SHACL={sp[ds_name][f'1:{ratio}']['SHACL-Cal']['aurc']:.4f}", flush=True)
        res["selective_prior_sensitivity"] = sp
        save_json(out_path, res)

    return res


# Part 2: Five-seed cross-seed stability evaluation
def compute_pairwise_stability_with_ci(results: List[RankingEvalResult]) -> Dict[str, float]:
    """Compute mean, std, and 95% CI across all C(S,2) seed pairs (10 pairs for S=5)."""
    from metrics import _rbo_at_k

    S = len(results)
    top10_all = np.stack([np.concatenate([r.top10_tail, r.top10_head], axis=0) for r in results], axis=0)
    Q = top10_all.shape[1]
    if Q > 4000:
        rng = np.random.default_rng(42)
        top10_sub = top10_all[:, rng.choice(Q, size=4000, replace=False), :]
    else:
        top10_sub = top10_all
    Qs = top10_sub.shape[1]

    j1_p, j10_p, rbo_p = [], [], []
    for i in range(S):
        for j in range(i + 1, S):
            a, b = top10_sub[i], top10_sub[j]
            j1_p.append(float(np.mean(a[:, 0] == b[:, 0])))
            j10_sum = rbo_sum = 0.0
            for q in range(Qs):
                s10a, s10b = set(a[q].tolist()), set(b[q].tolist())
                j10_sum += len(s10a & s10b) / float(len(s10a | s10b))
                rbo_sum += _rbo_at_k(a[q], b[q], p=0.9)
            j10_p.append(j10_sum / Qs)
            rbo_p.append(rbo_sum / Qs)

    def _stats(vals):
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        ci95 = float(1.96 * sd / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return mu, sd, ci95

    j1_m, j1_s, j1_c = _stats(j1_p)
    j10_m, j10_s, j10_c = _stats(j10_p)
    rbo_m, rbo_s, rbo_c = _stats(rbo_p)
    return {
        "n_seeds": S, "n_pairs": len(rbo_p),
        "j1_mean": j1_m, "j1_std": j1_s, "j1_ci95": j1_c,
        "j10_mean": j10_m, "j10_std": j10_s, "j10_ci95": j10_c,
        "rbo10_mean": rbo_m, "rbo10_std": rbo_s, "rbo10_ci95": rbo_c,
    }


def run_five_seed_stability():
    out_path = os.path.join(RES_DIR, "dami_5seed_stability.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}

    seeds5 = [42, 101, 202, 303, 404]
    for ds_name in ["Yago14k", "FB15k187", "NELL-995+", "NELL-995+_10_30_10"]:
        gc.collect(); torch.cuda.empty_cache()
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        if ds_name not in res:
            res[ds_name] = {}
        bs = 128 if ds.num_entities > 50000 else 256
        val_tr = ds.valid[:8000] if len(ds.valid) > 8000 else ds.valid

        for m_name in ["TransE", "DistMult", "ComplEx", "RotatE"]:
            if m_name in res[ds_name]:
                print(f"[5-Seed Skip cached] {ds_name} | {m_name}", flush=True)
                continue
            rks_by_m = {"Vanilla": [], "HardFilter": [], "SHACL-Cal": []}
            mrrs_by_m = {"Vanilla": [], "HardFilter": [], "SHACL-Cal": []}
            sems_by_m = {"Vanilla": [], "HardFilter": [], "SHACL-Cal": []}
            eces_by_m = {"Vanilla": [], "HardFilter": [], "SHACL-Cal": []}

            for seed in seeds5:
                model = get_or_train(ds, m_name, seed)
                val_b = build_calibration_batch(model, ds, store, val_tr, 2, 2, seed=seed)
                test_b = build_calibration_batch(model, ds, store, ds.test[:10000], 2, 2, seed=seed + 999)
                cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
                for c in cals:
                    c.fit(val_b, ds, store)
                rk_map = evaluate_multiple_calibrators_shared(model, cals, ds, store, ds.test, batch_size=bs)
                for c in cals:
                    rks_by_m[c.name].append(rk_map[c.name])
                    mrrs_by_m[c.name].append(rk_map[c.name].mrr)
                    sems_by_m[c.name].append(rk_map[c.name].sem10)
                    eces_by_m[c.name].append(evaluate_calibration(c.predict_proba_batch(test_b), test_b)["ece"])

            entry = {}
            for mn in ["Vanilla", "HardFilter", "SHACL-Cal"]:
                st = compute_pairwise_stability_with_ci(rks_by_m[mn])
                mrr_arr = np.asarray(mrrs_by_m[mn])
                sem_arr = np.asarray(sems_by_m[mn])
                ece_arr = np.asarray(eces_by_m[mn])
                entry[mn] = {
                    "mrr_per_seed": [float(x) for x in mrr_arr],
                    "mrr_mean": float(mrr_arr.mean()), "mrr_std": float(mrr_arr.std(ddof=1)),
                    "sem10_mean": float(sem_arr.mean()), "sem10_std": float(sem_arr.std(ddof=1)),
                    "ece_mean": float(ece_arr.mean()), "ece_std": float(ece_arr.std(ddof=1)),
                    "stability_5seed": st,
                }
            # Paired per-seed differences (5 seeds): SHACL-Cal minus Vanilla & HardFilter
            entry["paired_delta_vs_vanilla"] = {
                "mrr_deltas": [float(a - b) for a, b in zip(mrrs_by_m["SHACL-Cal"], mrrs_by_m["Vanilla"])],
                "all_5_positive_mrr": bool(all(a > b for a, b in zip(mrrs_by_m["SHACL-Cal"], mrrs_by_m["Vanilla"]))),
                "all_5_positive_sem10": bool(all(a > b for a, b in zip(sems_by_m["SHACL-Cal"], sems_by_m["Vanilla"]))),
                "all_5_lower_ece": bool(all(a < b for a, b in zip(eces_by_m["SHACL-Cal"], eces_by_m["Vanilla"]))),
            }
            res[ds_name][m_name] = entry
            save_json(out_path, res)
            sv = entry["Vanilla"]["stability_5seed"]
            ss = entry["SHACL-Cal"]["stability_5seed"]
            print(
                f"  [5-Seed | {ds_name} | {m_name}] "
                f"RBO@10: Van={sv['rbo10_mean']:.4f}±{sv['rbo10_ci95']:.4f} -> SHACL={ss['rbo10_mean']:.4f}±{ss['rbo10_ci95']:.4f} | "
                f"J@10: Van={sv['j10_mean']:.4f}±{sv['j10_ci95']:.4f} -> SHACL={ss['j10_mean']:.4f}±{ss['j10_ci95']:.4f}",
                flush=True,
            )

    return res


if __name__ == "__main__":
    t0 = time.time()
    print("=== Starting DAMI P0/P1 Revision Suite ===", flush=True)
    run_zero_retraining_studies()
    run_five_seed_stability()
    print(f"\n=== ALL DAMI P0/P1 REVISION EXPERIMENTS DONE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)
