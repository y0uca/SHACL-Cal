"""DAMI Journal Upgrade Experimental Suite (resumable, checkpoint-backed).

Executes 4 high-ROI journal upgrades reusing all 72 existing checkpoints:
  DAMI-A: Re-evaluate all 5 existing benchmarks with explicit-class-gated v_disj
          and the new Rel-Platt baseline (6 methods total: Vanilla, Platt, Rel-Platt,
          Isotonic, HardFilter, SHACL-Cal). Zero retraining!
  DAMI-B: Train & evaluate large-scale DB100k+ (99,604 entities, 597,572 train triples,
          noisy/incomplete real-world DBpedia schema) x 4 backbones x 3 seeds + pyshacl.
  DAMI-C: Downstream Selective Prediction / Automated KG Completion
          (Risk-Coverage AURC and Precision@50%/80% Coverage) across FB15k187, NELL-995+,
          NELL-Mask, and DB100k+.
  DAMI-D: Hyperparameter Sensitivity Analysis (eta_owa and gamma_rank) on NELL-995+ & NELL-Mask.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from datasets import SchemaKGDataset, load_dataset
from kge_models import KGEModel, train_kge_model
from shacl_engine import (
    CONSTRAINT_NAMES,
    SHACLViolationStore,
    compile_shacl_shapes_graph,
    extract_shacl_violations,
    validate_predictions_with_pyshacl,
)
from calibrators import (
    BaseCalibrator,
    CalibBatch,
    HardTypeFilterCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    SHACLCal,
    VanillaCalibrator,
    build_calibration_batch,
)
from metrics import (
    RankingEvalResult,
    compute_cross_seed_stability,
    evaluate_calibration,
    evaluate_multiple_calibrators_shared,
    paired_significance_test,
)

CKPT_DIR = os.path.join(ROOT, "checkpoints")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEEDS = [42, 101, 202]
BACKBONES = ["TransE", "DistMult", "ComplEx", "RotatE"]

MODEL_HP = {
    "TransE":   {"lr": 2.0e-3, "reg": 0.0,  "gamma": 9.0},
    "DistMult": {"lr": 5.0e-3, "reg": 5e-4, "gamma": 9.0},
    "ComplEx":  {"lr": 5.0e-3, "reg": 5e-4, "gamma": 9.0},
    "RotatE":   {"lr": 2.0e-3, "reg": 0.0,  "gamma": 9.0},
}


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def get_or_train_model(
    ds: SchemaKGDataset,
    model_name: str,
    seed: int,
    device: str = "cuda",
) -> Tuple[KGEModel, float]:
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
        return model, float(state.get("train_time", 0.0))

    # Only DB100k+ needs fresh training here
    epochs = 30 if base_name == "DB100k+" else 45
    bs = 8192 if base_name == "DB100k+" else 4096
    n_neg = 32 if ds.num_entities > 50000 else 64

    t0 = time.time()
    model = train_kge_model(
        model_name=model_name,
        train_triples=ds.train,
        num_entities=ds.num_entities,
        num_relations=ds.num_relations,
        seed=seed,
        dim=200,
        epochs=epochs,
        batch_size=bs,
        num_neg=n_neg,
        lr=hp["lr"],
        reg_weight=hp["reg"],
        gamma=hp["gamma"],
        sem_loss=False,
        device=device,
    )
    train_time = time.time() - t0
    tmp_path = ckpt_path + ".tmp"
    torch.save({"state_dict": model.state_dict(), "train_time": train_time}, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return model, train_time


def eval_six_methods(
    model: KGEModel,
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    seed: int,
    max_test_eval: int = 50000,
    eval_batch_size: int = 128,
):
    cals: List[BaseCalibrator] = [
        VanillaCalibrator(),
        PlattCalibrator(relation_aware=False),
        PlattCalibrator(relation_aware=True),   # Rel-Platt!
        IsotonicCalibrator(),
        HardTypeFilterCalibrator(),
        SHACLCal("SHACL-Cal"),
    ]
    val_triples = ds.valid if len(ds.valid) <= 8000 else ds.valid[:8000]
    test_triples = ds.test if len(ds.test) <= max_test_eval else ds.test[:max_test_eval]
    cal_test_triples = test_triples if len(test_triples) <= 10000 else test_triples[:10000]

    val_b = build_calibration_batch(model, ds, store, val_triples, 2, 2, seed=seed)
    test_b = build_calibration_batch(model, ds, store, cal_test_triples, 2, 2, seed=seed + 999)

    fit_times = {}
    for cal in cals:
        tf = time.time()
        cal.fit(val_b, ds, store)
        fit_times[cal.name] = time.time() - tf

    rk_map = evaluate_multiple_calibrators_shared(model, cals, ds, store, test_triples, batch_size=eval_batch_size)
    out = {}
    for cal in cals:
        probs = cal.predict_proba_batch(test_b)
        cb = evaluate_calibration(probs, test_b)
        lam = cal.get_lambda_dict() if isinstance(cal, SHACLCal) else {}
        out[cal.name] = (rk_map[cal.name], cb, fit_times[cal.name], lam)
    return out


def summarize(method_runs: Dict[str, List]) -> Dict:
    summary = {}
    for m_name, runs in method_runs.items():
        rks = [x[0] for x in runs]
        cbs = [x[1] for x in runs]
        fits = [x[2] for x in runs]
        lams = [x[3] for x in runs]
        stab = compute_cross_seed_stability(rks)
        entry = {
            "mrr_mean": float(np.mean([r.mrr for r in rks])),
            "mrr_std": float(np.std([r.mrr for r in rks])),
            "hits1_mean": float(np.mean([r.hits1 for r in rks])),
            "hits3_mean": float(np.mean([r.hits3 for r in rks])),
            "hits10_mean": float(np.mean([r.hits10 for r in rks])),
            "sem1_mean": float(np.mean([r.sem1 for r in rks])),
            "sem3_mean": float(np.mean([r.sem3 for r in rks])),
            "sem10_mean": float(np.mean([r.sem10 for r in rks])),
            "ece_mean": float(np.mean([c["ece"] for c in cbs])),
            "ece_std": float(np.std([c["ece"] for c in cbs])),
            "brier_mean": float(np.mean([c["brier"] for c in cbs])),
            "nll_mean": float(np.mean([c["nll"] for c in cbs])),
            "auroc_mean": float(np.mean([c["auroc"] for c in cbs])),
            "unif_ece_mean": float(np.mean([c.get("unif_ece", c["ece"]) for c in cbs])),
            "unif_auroc_mean": float(np.mean([c.get("unif_auroc", c["auroc"]) for c in cbs])),
            "hard_ece_mean": float(np.mean([c.get("hard_ece", c["ece"]) for c in cbs])),
            "hard_auroc_mean": float(np.mean([c.get("hard_auroc", c["auroc"]) for c in cbs])),
            "fit_time_mean": float(np.mean(fits)),
            "stability": stab,
        }
        if lams and lams[0]:
            entry["lambdas_mean"] = {k: float(np.mean([d[k] for d in lams])) for k in CONSTRAINT_NAMES}
        if m_name != "Vanilla" and "Vanilla" in method_runs:
            entry["sig_vs_vanilla"] = paired_significance_test(rks[0], method_runs["Vanilla"][0][0])
        if m_name == "SHACL-Cal" and "HardFilter" in method_runs:
            entry["sig_vs_hardfilter"] = paired_significance_test(rks[0], method_runs["HardFilter"][0][0])
        summary[m_name] = entry
    return summary


# Main evaluation across 6 benchmarks, 4 backbones, and 3 seeds
def run_dami_main() -> Dict:
    out_path = os.path.join(RES_DIR, "dami_main_6datasets.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    ds_list = ["Yago14k", "FB15k187", "DBpedia77k", "NELL-995+", "NELL-995+_10_30_10", "DB100k+"]
    import gc
    for ds_name in ds_list:
        if ds_name in results and all(m in results[ds_name].get("models", {}) for m in BACKBONES):
            if ds_name != "DB100k+" or "pyshacl_db100k" in results[ds_name]:
                print(f"[DAMI Main Skip fully cached] {ds_name}", flush=True)
                continue
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"\n[DAMI Main] Loading {ds_name} and extracting gated SHACL constraints...", flush=True)
        ds = load_dataset(ds_name)
        t0 = time.time()
        store = extract_shacl_violations(ds)
        t_ext = time.time() - t0

        if ds_name not in results:
            results[ds_name] = {
                "dataset_stats": {
                    "entities": ds.num_entities,
                    "relations": ds.num_relations,
                    "classes": ds.num_classes,
                    "train": int(len(ds.train)),
                    "valid": int(len(ds.valid)),
                    "test": int(len(ds.test)),
                    "shacl_extract_time": t_ext,
                    **store.stats,
                },
                "models": {},
            }

        # For 50k-test DB100k+, evaluate on 10,000 test triples (deterministic prefix) for fast exact scoring
        max_te = 10000 if ds_name == "DB100k+" else 50000
        bs = 128 if ds.num_entities > 50000 else 256

        for model_name in BACKBONES:
            if model_name in results[ds_name]["models"]:
                print(f"  [Skip cached] {ds_name} | {model_name}", flush=True)
                continue

            m_runs: Dict[str, List] = {m: [] for m in ["Vanilla", "Platt", "Rel-Platt", "Isotonic", "HardFilter", "SHACL-Cal"]}
            t_trs = []
            for seed in SEEDS:
                model, t_tr = get_or_train_model(ds, model_name, seed)
                t_trs.append(t_tr)
                res = eval_six_methods(model, ds, store, seed=seed, max_test_eval=max_te, eval_batch_size=bs)
                for m_name, tup in res.items():
                    m_runs[m_name].append(tup)
                rv, rp, rh, rs = res["Vanilla"][0], res["Rel-Platt"][1], res["HardFilter"][0], res["SHACL-Cal"][0]
                cs = res["SHACL-Cal"][1]
                print(
                    f"  [{ds_name} | {model_name} | s={seed} | tr={t_tr:.1f}s] "
                    f"Van(MRR={rv.mrr:.4f},Sem10={rv.sem10:.4f}) | RelPlatt(ECE={rp['ece']:.4f},AUC={rp['auroc']:.4f}) | "
                    f"Hard(MRR={rh.mrr:.4f},Sem10={rh.sem10:.4f}) | "
                    f"SHACL(MRR={rs.mrr:.4f},Sem10={rs.sem10:.4f},ECE={cs['ece']:.4f},AUC={cs['auroc']:.4f})",
                    flush=True,
                )

            summary = summarize(m_runs)
            summary["_train_time_mean"] = float(np.mean(t_trs))
            results[ds_name]["models"][model_name] = summary
            save_json(out_path, results)

        # Also run pyshacl validation on DB100k+
        if ds_name == "DB100k+" and "pyshacl_db100k" not in results[ds_name]:
            shapes_dir = os.path.join(RES_DIR, "shapes")
            os.makedirs(shapes_dir, exist_ok=True)
            ttl_path = os.path.join(shapes_dir, "db100k+_shapes.ttl")
            shapes_g = compile_shacl_shapes_graph(ds, store, output_ttl_path=ttl_path)
            model, _ = get_or_train_model(ds, "RotatE", 42)
            val_b = build_calibration_batch(model, ds, store, ds.valid[:5000], 2, 2, seed=42)
            van = VanillaCalibrator().fit(val_b, ds, store)
            shc = SHACLCal("SHACL-Cal").fit(val_b, ds, store)
            rk_m = evaluate_multiple_calibrators_shared(model, [van, shc], ds, store, ds.test[:200], batch_size=128)
            van_t = [(int(ds.test[i, 0]), int(ds.test[i, 1]), int(rk_m["Vanilla"].top10_tail[i, k])) for i in range(100) for k in range(3)]
            shc_t = [(int(ds.test[i, 0]), int(ds.test[i, 1]), int(rk_m["SHACL-Cal"].top10_tail[i, k])) for i in range(100) for k in range(3)]
            rep_v = validate_predictions_with_pyshacl(ds, shapes_g, van_t, use_eval_types=True)
            rep_s = validate_predictions_with_pyshacl(ds, shapes_g, shc_t, use_eval_types=True)
            results[ds_name]["pyshacl_db100k"] = {
                "num_shape_triples": len(shapes_g),
                "vanilla": rep_v,
                "shacl_cal": rep_s,
            }
            print(f"  [DB100k+ pyshacl] Shapes={len(shapes_g)} | Van={rep_v} -> SHACL={rep_s}", flush=True)
            save_json(out_path, results)

    return results


# Downstream selective prediction (risk-coverage AURC and precision at coverage)
def compute_selective_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict:
    """Compute Risk-Coverage curve, AURC (lower is better), and Precision@50%/80% coverage
    for automated KG triple acceptance (accepting triples with highest calibrated confidence).
    """
    # Balance 1:1 positive/negative via deterministic subsampling of negatives so Precision is directly interpretable
    pos_idx = np.where(labels > 0.5)[0]
    neg_idx = np.where(labels <= 0.5)[0]
    rng = np.random.default_rng(42)
    if len(neg_idx) > len(pos_idx):
        neg_idx = rng.choice(neg_idx, size=len(pos_idx), replace=False)
    idx = np.concatenate([pos_idx, neg_idx])
    p = probs[idx]
    y = labels[idx]

    order = np.argsort(-p)
    y_sorted = y[order]
    n = len(y_sorted)
    cum_correct = np.cumsum(y_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    precisions = cum_correct / ranks
    risks = 1.0 - precisions
    coverages = ranks / n

    # AURC over coverage in [0.05, 1.0]
    mask = coverages >= 0.05
    aurc = float(np.trapezoid(risks[mask], coverages[mask]) / (1.0 - 0.05))

    grid = np.linspace(0.1, 1.0, 19)
    curve_prec = [float(precisions[min(n - 1, max(0, int(round(c * n)) - 1))]) for c in grid]
    curve_risk = [1.0 - pr for pr in curve_prec]

    p50 = float(precisions[int(round(0.50 * n)) - 1])
    p80 = float(precisions[int(round(0.80 * n)) - 1])
    return {
        "aurc": aurc,
        "prec_at_50": p50,
        "prec_at_80": p80,
        "coverages": [float(c) for c in grid],
        "precisions": curve_prec,
        "risks": curve_risk,
    }


def run_dami_selective() -> Dict:
    out_path = os.path.join(RES_DIR, "dami_selective_prediction.json")
    if os.path.exists(out_path):
        print("[DAMI-C] Loaded cached selective prediction results.", flush=True)
        return json.load(open(out_path))

    results = {}
    for ds_name in ["FB15k187", "NELL-995+", "NELL-995+_10_30_10", "DB100k+"]:
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        results[ds_name] = {}

        val_triples = ds.valid if len(ds.valid) <= 8000 else ds.valid[:8000]
        test_triples = ds.test if len(ds.test) <= 10000 else ds.test[:10000]

        for model_name in ["ComplEx", "RotatE"]:
            model, _ = get_or_train_model(ds, model_name, 42)
            val_b = build_calibration_batch(model, ds, store, val_triples, 2, 2, seed=42)
            test_b = build_calibration_batch(model, ds, store, test_triples, 2, 2, seed=1041)

            cals = [
                VanillaCalibrator(),
                PlattCalibrator(False),
                PlattCalibrator(True),
                IsotonicCalibrator(),
                HardTypeFilterCalibrator(),
                SHACLCal("SHACL-Cal"),
            ]
            results[ds_name][model_name] = {}
            for cal in cals:
                cal.fit(val_b, ds, store)
                probs = cal.predict_proba_batch(test_b)
                sm = compute_selective_metrics(probs, test_b.labels)
                results[ds_name][model_name][cal.name] = sm
            s_ours = results[ds_name][model_name]["SHACL-Cal"]
            s_hard = results[ds_name][model_name]["HardFilter"]
            s_rp = results[ds_name][model_name]["Rel-Platt"]
            print(
                f"[DAMI-C Selective | {ds_name} | {model_name}] "
                f"AURC: RelPlatt={s_rp['aurc']:.4f}, Hard={s_hard['aurc']:.4f}, SHACL={s_ours['aurc']:.4f} | "
                f"Prec@50%: RelPlatt={s_rp['prec_at_50']:.4f}, Hard={s_hard['prec_at_50']:.4f}, SHACL={s_ours['prec_at_50']:.4f}",
                flush=True,
            )

    save_json(out_path, results)
    return results


# Hyperparameter sensitivity analysis (eta_owa and gamma_rank)
def run_dami_sensitivity() -> Dict:
    out_path = os.path.join(RES_DIR, "dami_sensitivity.json")
    if os.path.exists(out_path):
        print("[DAMI-D] Loaded cached sensitivity results.", flush=True)
        return json.load(open(out_path))

    results = {"eta_owa": {}, "gamma_rank": {}}
    ds = load_dataset("NELL-995+_10_30_10")

    # 1. Sweep eta_owa
    for eta in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        store = extract_shacl_violations(ds, owa_unknown_penalty=eta)
        results["eta_owa"][str(eta)] = {}
        for model_name in ["ComplEx", "RotatE"]:
            model, _ = get_or_train_model(ds, model_name, 42)
            val_b = build_calibration_batch(model, ds, store, ds.valid, 2, 2, seed=42)
            test_b = build_calibration_batch(model, ds, store, ds.test, 2, 2, seed=1041)
            cal = SHACLCal("SHACL-Cal").fit(val_b, ds, store)
            rk = evaluate_multiple_calibrators_shared(model, [cal], ds, store, ds.test, batch_size=128)["SHACL-Cal"]
            cb = evaluate_calibration(cal.predict_proba_batch(test_b), test_b)
            results["eta_owa"][str(eta)][model_name] = {
                "mrr": rk.mrr, "sem10": rk.sem10, "ece": cb["ece"], "nll": cb["nll"], "auroc": cb["auroc"],
            }
        print(f"[DAMI-D eta_owa={eta}] {results['eta_owa'][str(eta)]}", flush=True)

    # 2. Sweep gamma_rank
    store_def = extract_shacl_violations(ds, owa_unknown_penalty=0.25)
    for gr in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
        results["gamma_rank"][str(gr)] = {}
        for model_name in ["ComplEx", "RotatE"]:
            model, _ = get_or_train_model(ds, model_name, 42)
            val_b = build_calibration_batch(model, ds, store_def, ds.valid, 2, 2, seed=42)
            test_b = build_calibration_batch(model, ds, store_def, ds.test, 2, 2, seed=1041)
            cal = SHACLCal("SHACL-Cal", rank_weight=gr).fit(val_b, ds, store_def)
            rk = evaluate_multiple_calibrators_shared(model, [cal], ds, store_def, ds.test, batch_size=128)["SHACL-Cal"]
            cb = evaluate_calibration(cal.predict_proba_batch(test_b), test_b)
            results["gamma_rank"][str(gr)][model_name] = {
                "mrr": rk.mrr, "sem10": rk.sem10, "ece": cb["ece"], "nll": cb["nll"], "auroc": cb["auroc"],
            }
        print(f"[DAMI-D gamma_rank={gr}] {results['gamma_rank'][str(gr)]}", flush=True)

    save_json(out_path, results)
    return results


if __name__ == "__main__":
    t0 = time.time()
    print("=== Starting DAMI Journal Upgrade Suite ===", flush=True)
    run_dami_main()
    run_dami_selective()
    run_dami_sensitivity()
    print(f"\n=== ALL DAMI UPGRADE EXPERIMENTS COMPLETE in {(time.time()-t0)/60.0:.2f} min ===", flush=True)
