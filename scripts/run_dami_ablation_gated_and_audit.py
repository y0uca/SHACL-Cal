"""
1. True apples-to-apples gated ablation study on NELL-Mask (NELL-995+_10_30_10) across ComplEx & RotatE x 3 seeds (42, 101, 202).
2. Expanded DB100k+ 3-random-10k-subset sampling audit across both ComplEx & RotatE including MRR, Sem@10, ECE, NLL, and AUROC.
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from datasets import load_dataset
from shacl_engine import extract_shacl_violations
from calibrators import VanillaCalibrator, HardTypeFilterCalibrator, SHACLCal, build_calibration_batch
from metrics import evaluate_multiple_calibrators_shared, evaluate_calibration
from run_dami_p1_revisions import get_or_train

RES_DIR = os.path.join(ROOT, "results")


def main():
    t0 = time.time()
    out = {}

    # 1. True Gated Ablation on NELL-Mask (ComplEx & RotatE x 3 seeds)
    print("=== [1] True Gated Ablation on NELL-Mask (3 seeds x ComplEx/RotatE) ===", flush=True)
    ds = load_dataset("NELL-995+_10_30_10")
    store = extract_shacl_violations(ds)
    seeds3 = [42, 101, 202]
    variants = [
        ("Full", [0, 1, 2, 3, 4], True),
        ("w/o_Explicit", [1, 2, 3, 4], True),
        ("w/o_SoftType", [0, 2, 3, 4], True),
        ("w/o_Signature", [0, 1, 3, 4], True),
        ("w/o_Card", [0, 1, 2, 4], True),
        ("w/o_Disjoint", [0, 1, 2, 3], True),
        ("ExplicitOnly", [0], True),
        ("GlobalCal", [0, 1, 2, 3, 4], False),
    ]

    abl = {}
    for b_name in ["ComplEx", "RotatE"]:
        abl[b_name] = {vn: {"mrr": [], "sem10": [], "ece": [], "nll": [], "auroc": []} for vn, _, _ in variants}
        for seed in seeds3:
            model = get_or_train(ds, b_name, seed)
            val_b = build_calibration_batch(model, ds, store, ds.valid, 2, 2, seed=seed)
            test_b = build_calibration_batch(model, ds, store, ds.test, 2, 2, seed=seed + 999)
            cals = [SHACLCal(vn, active_indices=idx, relation_aware=ra).fit(val_b, ds, store) for vn, idx, ra in variants]
            rks = evaluate_multiple_calibrators_shared(model, cals, ds, store, ds.test, batch_size=128)
            for c in cals:
                cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                rk = rks[c.name]
                abl[b_name][c.name]["mrr"].append(float(rk.mrr))
                abl[b_name][c.name]["sem10"].append(float(rk.sem10))
                abl[b_name][c.name]["ece"].append(float(cb["ece"]))
                abl[b_name][c.name]["nll"].append(float(cb["nll"]))
                abl[b_name][c.name]["auroc"].append(float(cb["auroc"]))

    abl_summary = {}
    print("\n--- GATED NELL-Mask Ablation Summary (avg ComplEx & RotatE, 3 seeds) ---")
    for vn, _, _ in variants:
        mrr = float(np.mean([np.mean(abl[b][vn]["mrr"]) for b in ["ComplEx", "RotatE"]]))
        sem10 = float(np.mean([np.mean(abl[b][vn]["sem10"]) for b in ["ComplEx", "RotatE"]]))
        ece = float(np.mean([np.mean(abl[b][vn]["ece"]) for b in ["ComplEx", "RotatE"]]))
        nll = float(np.mean([np.mean(abl[b][vn]["nll"]) for b in ["ComplEx", "RotatE"]]))
        auroc = float(np.mean([np.mean(abl[b][vn]["auroc"]) for b in ["ComplEx", "RotatE"]]))
        abl_summary[vn] = {"mrr": mrr, "sem10": sem10, "ece": ece, "nll": nll, "auroc": auroc}
        print(f"  {vn:15s} | MRR={mrr:.4f} | Sem10={sem10:.4f} | ECE={ece:.4f} | NLL={nll:.4f} | AUC={auroc:.4f}", flush=True)
    out["nell_mask_gated_ablation"] = {"per_backbone": abl, "macro_avg": abl_summary}

    # 2. Expanded DB100k+ Sampling Audit (ComplEx & RotatE: MRR, Sem@10, ECE, NLL, AUROC)
    print("\n=== [2] Expanded DB100k+ 3-Random-10k Sampling Audit (ComplEx & RotatE) ===", flush=True)
    gc.collect(); torch.cuda.empty_cache()
    ds_db = load_dataset("DB100k+")
    st_db = extract_shacl_violations(ds_db)
    N = len(ds_db.test)
    subsets = {
        "prefix_10k": ds_db.test[:10000],
        "rand_10k_a": ds_db.test[np.random.default_rng(101).choice(N, 10000, replace=False)],
        "rand_10k_b": ds_db.test[np.random.default_rng(202).choice(N, 10000, replace=False)],
        "rand_10k_c": ds_db.test[np.random.default_rng(303).choice(N, 10000, replace=False)],
    }

    audit = {}
    for b_name in ["ComplEx", "RotatE"]:
        audit[b_name] = {}
        model = get_or_train(ds_db, b_name, 42)
        val_b = build_calibration_batch(model, ds_db, st_db, ds_db.valid[:8000], 2, 2, seed=42)
        cals = [
            VanillaCalibrator().fit(val_b, ds_db, st_db),
            HardTypeFilterCalibrator().fit(val_b, ds_db, st_db),
            SHACLCal("SHACL-Cal").fit(val_b, ds_db, st_db),
        ]
        for s_name, sub_tr in subsets.items():
            test_b = build_calibration_batch(model, ds_db, st_db, sub_tr, 2, 2, seed=1041)
            rks = evaluate_multiple_calibrators_shared(model, cals, ds_db, st_db, sub_tr, batch_size=128)
            audit[b_name][s_name] = {}
            for c in cals:
                cb = evaluate_calibration(c.predict_proba_batch(test_b), test_b)
                rk = rks[c.name]
                audit[b_name][s_name][c.name] = {
                    "mrr": float(rk.mrr), "sem10": float(rk.sem10),
                    "ece": float(cb["ece"]), "nll": float(cb["nll"]), "auroc": float(cb["auroc"]),
                }
            v = audit[b_name][s_name]["Vanilla"]
            h = audit[b_name][s_name]["HardFilter"]
            s = audit[b_name][s_name]["SHACL-Cal"]
            print(
                f"  [{b_name:7s} | {s_name:10s}] MRR: Van={v['mrr']:.4f} Hard={h['mrr']:.4f} Ours={s['mrr']:.4f} (dH={s['mrr']-h['mrr']:+.4f}) | "
                f"Sem10={s['sem10']:.4f} | ECE={s['ece']:.4f} | NLL={s['nll']:.4f}",
                flush=True,
            )
    out["db100k_sampling_audit_v2"] = audit

    out_path = os.path.join(RES_DIR, "dami_ablation_gated_and_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
