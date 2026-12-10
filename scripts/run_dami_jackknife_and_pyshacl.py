"""
Compute statistically rigorous Leave-One-Seed-Out Jackknife U-statistic SE/CI (df = S - 1 = 4, t_{4,0.975} = 2.7764)
and exact 10/10 pair win rates for 5-seed stability (zero retraining; reuses saved checkpoints),
plus independent W3C pyshacl audit on NELL-Mask evaluated against the full ground-truth NELL-995+ SHACL shapes.
"""
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from datasets import load_dataset
from shacl_engine import extract_shacl_violations, compile_shacl_shapes_graph, validate_predictions_with_pyshacl
from calibrators import VanillaCalibrator, HardTypeFilterCalibrator, SHACLCal, build_calibration_batch
from metrics import evaluate_multiple_calibrators_shared, _rbo_at_k
from run_dami_p1_revisions import get_or_train

RES_DIR = os.path.join(ROOT, "results")
T_CRIT_DF4 = 2.7764451051977987  # exact scipy.stats.t.ppf(0.975, df=4)


def jackknife_u_stat(mat: np.ndarray) -> Dict[str, float]:
    """Symmetric S x S pairwise matrix -> U-statistic mean, leave-one-seed-out Jackknife SE, and 95% t-CI (df=S-1)."""
    S = mat.shape[0]
    iu = np.triu_indices(S, k=1)
    pair_vals = mat[iu]
    u_full = float(pair_vals.mean())
    loo = []
    for k in range(S):
        idx = [i for i in range(S) if i != k]
        sub = mat[np.ix_(idx, idx)]
        loo.append(float(sub[np.triu_indices(S - 1, k=1)].mean()))
    loo = np.asarray(loo, dtype=np.float64)
    se_jack = float(np.sqrt(((S - 1) / float(S)) * np.sum((loo - loo.mean()) ** 2)))
    ci95 = float(T_CRIT_DF4 * se_jack)
    return {
        "mean": u_full,
        "se_jack": se_jack,
        "ci95_jack": ci95,
        "pair_vals": [float(x) for x in pair_vals],
        "loo_means": [float(x) for x in loo],
    }


def compute_pairwise_matrices(results: List) -> Dict[str, np.ndarray]:
    S = len(results)
    top10_all = np.stack([np.concatenate([r.top10_tail, r.top10_head], axis=0) for r in results], axis=0)
    Q = top10_all.shape[1]
    if Q > 4000:
        rng = np.random.default_rng(42)
        top10_sub = top10_all[:, rng.choice(Q, size=4000, replace=False), :]
    else:
        top10_sub = top10_all
    Qs = top10_sub.shape[1]

    j10_mat = np.zeros((S, S), dtype=np.float64)
    rbo_mat = np.zeros((S, S), dtype=np.float64)
    for i in range(S):
        for j in range(i + 1, S):
            a, b = top10_sub[i], top10_sub[j]
            j10_sum = rbo_sum = 0.0
            for q in range(Qs):
                s10a, s10b = set(a[q].tolist()), set(b[q].tolist())
                j10_sum += len(s10a & s10b) / float(len(s10a | s10b))
                rbo_sum += _rbo_at_k(a[q], b[q], p=0.9)
            j10_mat[i, j] = j10_mat[j, i] = j10_sum / Qs
            rbo_mat[i, j] = rbo_mat[j, i] = rbo_sum / Qs
    return {"j10": j10_mat, "rbo10": rbo_mat}


def main():
    t0 = time.time()
    out_path = os.path.join(RES_DIR, "dami_5seed_jackknife.json")
    out = {}
    seeds5 = [42, 101, 202, 303, 404]

    # 1. Exact Leave-One-Seed-Out Jackknife U-statistic CIs across 4 datasets x 4 backbones x 5 seeds
    out["stability_jackknife"] = {}
    for ds_name in ["Yago14k", "FB15k187", "NELL-995+", "NELL-995+_10_30_10"]:
        gc.collect(); torch.cuda.empty_cache()
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        out["stability_jackknife"][ds_name] = {}
        bs = 128 if ds.num_entities > 50000 else 256
        val_tr = ds.valid[:8000] if len(ds.valid) > 8000 else ds.valid

        for m_name in ["TransE", "DistMult", "ComplEx", "RotatE"]:
            rks_by_m = {"Vanilla": [], "HardFilter": [], "SHACL-Cal": []}
            for seed in seeds5:
                model = get_or_train(ds, m_name, seed)
                val_b = build_calibration_batch(model, ds, store, val_tr, 2, 2, seed=seed)
                cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
                for c in cals:
                    c.fit(val_b, ds, store)
                rk_map = evaluate_multiple_calibrators_shared(model, cals, ds, store, ds.test, batch_size=bs)
                for c in cals:
                    rks_by_m[c.name].append(rk_map[c.name])

            mats = {mn: compute_pairwise_matrices(rks_by_m[mn]) for mn in ["Vanilla", "HardFilter", "SHACL-Cal"]}
            entry = {}
            for mn in ["Vanilla", "HardFilter", "SHACL-Cal"]:
                entry[mn] = {
                    "rbo10": jackknife_u_stat(mats[mn]["rbo10"]),
                    "j10": jackknife_u_stat(mats[mn]["j10"]),
                }
            # Paired difference Jackknife (SHACL-Cal minus Vanilla) accounting for shared seeds!
            diff_rbo = mats["SHACL-Cal"]["rbo10"] - mats["Vanilla"]["rbo10"]
            diff_j10 = mats["SHACL-Cal"]["j10"] - mats["Vanilla"]["j10"]
            dr = jackknife_u_stat(diff_rbo)
            dj = jackknife_u_stat(diff_j10)
            entry["paired_diff_vs_vanilla"] = {
                "rbo10": {**dr, "wins_out_of_10": int(sum(x > 0 for x in dr["pair_vals"])), "ci_excludes_zero": bool(dr["mean"] - dr["ci95_jack"] > 0 or dr["mean"] + dr["ci95_jack"] < 0)},
                "j10": {**dj, "wins_out_of_10": int(sum(x > 0 for x in dj["pair_vals"])), "ci_excludes_zero": bool(dj["mean"] - dj["ci95_jack"] > 0 or dj["mean"] + dj["ci95_jack"] < 0)},
            }
            out["stability_jackknife"][ds_name][m_name] = entry
            sr = entry["SHACL-Cal"]["rbo10"]
            vr = entry["Vanilla"]["rbo10"]
            pr = entry["paired_diff_vs_vanilla"]["rbo10"]
            print(
                f"  [{ds_name:18s} | {m_name:8s}] RBO@10: Van={vr['mean']:.4f}±{vr['ci95_jack']:.4f} -> "
                f"SHACL={sr['mean']:.4f}±{sr['ci95_jack']:.4f} | delta={pr['mean']:+.4f}±{pr['ci95_jack']:.4f} "
                f"(wins={pr['wins_out_of_10']}/10, sig={pr['ci_excludes_zero']})",
                flush=True,
            )

    # 2. Independent pyshacl validation on NELL-Mask against full ground-truth NELL-995+ SHACL shapes
    print("\n=== Running independent pyshacl audit on NELL-Mask (against ground-truth NELL-995+ shapes) ===", flush=True)
    ds_full = load_dataset("NELL-995+")
    store_full = extract_shacl_violations(ds_full)
    shapes_g = compile_shacl_shapes_graph(ds_full, store_full)

    ds_mask = load_dataset("NELL-995+_10_30_10")
    store_mask = extract_shacl_violations(ds_mask)
    model = get_or_train(ds_mask, "RotatE", 42)
    val_b = build_calibration_batch(model, ds_mask, store_mask, ds_mask.valid, 2, 2, seed=42)
    van = VanillaCalibrator().fit(val_b, ds_mask, store_mask)
    shc = SHACLCal("SHACL-Cal").fit(val_b, ds_mask, store_mask)
    rk_m = evaluate_multiple_calibrators_shared(model, [van, shc], ds_mask, store_mask, ds_mask.test[:200], batch_size=128)
    van_t = [(int(ds_mask.test[i, 0]), int(ds_mask.test[i, 1]), int(rk_m["Vanilla"].top10_tail[i, k])) for i in range(100) for k in range(3)]
    shc_t = [(int(ds_mask.test[i, 0]), int(ds_mask.test[i, 1]), int(rk_m["SHACL-Cal"].top10_tail[i, k])) for i in range(100) for k in range(3)]
    rep_v = validate_predictions_with_pyshacl(ds_full, shapes_g, van_t, use_eval_types=True)
    rep_s = validate_predictions_with_pyshacl(ds_full, shapes_g, shc_t, use_eval_types=True)
    out["pyshacl_nell_mask"] = {
        "num_shape_triples": len(shapes_g),
        "vanilla": rep_v,
        "shacl_cal": rep_s,
    }
    print(f"  [NELL-Mask pyshacl vs full NELL-995+ shapes] Triples={len(shapes_g)} | Van={rep_v} -> SHACL={rep_s}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
