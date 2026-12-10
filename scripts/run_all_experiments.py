"""Master reproducible experiment suite for SHACL-Cal (ESWC 2027).

Runs and persists all 5 experimental phases as structured JSON files under results/:
  Phase 1: Main Benchmark across 5 datasets x 4 KGE backbones x 3 seeds + Cross-Seed Stability
  Phase 2: Comparison & Synergy with Sem-Loss (Hubert et al., ESWC 2024)
  Phase 3: 8-Variant Ablation Study of SHACL Constraint Components & Relation Calibration
  Phase 4: Controlled Schema-Incompleteness Stress Tests (Entity Types & Relation Signatures)
  Phase 5: Real W3C SHACL (rdflib/pyshacl) Independent Conformance Validation, Timing & Case Studies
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

from datasets import SchemaKGDataset, load_dataset, make_masked_schema_variant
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
    evaluate_ranking_and_semantics,
    paired_significance_test,
)


CKPT_DIR = os.path.join(ROOT, "checkpoints")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEEDS = [42, 101, 202]
BACKBONES = ["TransE", "DistMult", "ComplEx", "RotatE"]

TRAIN_CFG = {
    "Yago14k":   {"epochs": 100, "batch_size": 1024, "num_neg": 64, "dim": 200},
    "FB15k187":  {"epochs": 45,  "batch_size": 4096, "num_neg": 64, "dim": 200},
    "DBpedia77k":{"epochs": 40,  "batch_size": 4096, "num_neg": 32, "dim": 200},
    "NELL-995+": {"epochs": 40,  "batch_size": 4096, "num_neg": 32, "dim": 200},
}

MODEL_HP = {
    "TransE":   {"lr": 2.0e-3, "reg": 0.0,   "gamma": 9.0},
    "DistMult": {"lr": 5.0e-3, "reg": 5e-4,  "gamma": 9.0},
    "ComplEx":  {"lr": 5.0e-3, "reg": 5e-4,  "gamma": 9.0},
    "RotatE":   {"lr": 2.0e-3, "reg": 0.0,   "gamma": 9.0},
}


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def get_or_train_model(
    ds: SchemaKGDataset,
    model_name: str,
    seed: int,
    sem_loss: bool = False,
    device: str = "cuda",
) -> Tuple[KGEModel, float]:
    """Load cached checkpoint if available, otherwise train and save."""
    mode = "semloss" if sem_loss else "vanilla"
    base_name = "NELL-995+" if ds.name == "NELL-995+_10_30_10" else ds.name
    sub_dir = os.path.join(CKPT_DIR, base_name)
    os.makedirs(sub_dir, exist_ok=True)
    ckpt_path = os.path.join(sub_dir, f"{model_name}_seed{seed}_{mode}.pt")

    cfg = TRAIN_CFG[base_name]
    hp = MODEL_HP[model_name]
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    if os.path.exists(ckpt_path):
        model = KGEModel(model_name, ds.num_entities, ds.num_relations, dim=cfg["dim"], gamma=hp["gamma"]).to(dev)
        state = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model.load_state_dict(state["state_dict"])
        model.eval()
        return model, float(state.get("train_time", 0.0))

    dom_ok = ran_ok = None
    if sem_loss:
        dom_ok, ran_ok, _, _ = ds.build_conformance_masks(use_eval_schema=False)

    t0 = time.time()
    model = train_kge_model(
        model_name=model_name,
        train_triples=ds.train,
        num_entities=ds.num_entities,
        num_relations=ds.num_relations,
        seed=seed,
        dim=cfg["dim"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        num_neg=cfg["num_neg"],
        lr=hp["lr"],
        reg_weight=hp["reg"],
        gamma=hp["gamma"],
        sem_loss=sem_loss,
        dom_ok_mask=dom_ok,
        ran_ok_mask=ran_ok,
        sem_alpha=0.5,
        device=device,
    )
    train_time = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "train_time": train_time}, ckpt_path)
    return model, train_time


def _eval_test_subset(ds: SchemaKGDataset) -> np.ndarray:
    """Use full test set for every dataset (DBpedia77k has 32,934 triples; GPU handles all cleanly)."""
    return ds.test


def eval_single_setting(
    model: KGEModel,
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    calibrators: List[BaseCalibrator],
    seed: int,
    eval_batch_size: int = 256,
) -> Dict[str, Tuple[RankingEvalResult, Dict[str, float], float, Dict[str, float]]]:
    """Fit each calibrator on validation and evaluate ranking, semantics, and calibration on test."""
    test_triples = _eval_test_subset(ds)
    # Cap calibration batch positive source at 10,000 triples for DBpedia77k speed while keeping exact ranking on all test triples
    val_triples = ds.valid if len(ds.valid) <= 8000 else ds.valid[:8000]
    cal_test_triples = test_triples if len(test_triples) <= 10000 else test_triples[:10000]

    val_b = build_calibration_batch(model, ds, store, val_triples, neg_per_pos_uniform=2, neg_per_pos_hard=2, seed=seed)
    test_b = build_calibration_batch(model, ds, store, cal_test_triples, neg_per_pos_uniform=2, neg_per_pos_hard=2, seed=seed + 999)

    fit_times = {}
    for cal in calibrators:
        tf = time.time()
        cal.fit(val_b, ds, store)
        fit_times[cal.name] = time.time() - tf

    rk_map = evaluate_multiple_calibrators_shared(model, calibrators, ds, store, test_triples, batch_size=eval_batch_size)

    out = {}
    for cal in calibrators:
        rk = rk_map[cal.name]
        probs = cal.predict_proba_batch(test_b)
        cb = evaluate_calibration(probs, test_b)
        lam = cal.get_lambda_dict() if isinstance(cal, SHACLCal) else {}
        out[cal.name] = (rk, cb, fit_times[cal.name], lam)
    return out


def summarize_across_seeds(
    method_runs: Dict[str, List[Tuple[RankingEvalResult, Dict[str, float], float, Dict[str, float]]]],
    ref_baseline: str = "Vanilla",
) -> Dict[str, Dict]:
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
            "unif_brier_mean": float(np.mean([c.get("unif_brier", c["brier"]) for c in cbs])),
            "unif_auroc_mean": float(np.mean([c.get("unif_auroc", c["auroc"]) for c in cbs])),
            "hard_ece_mean": float(np.mean([c.get("hard_ece", c["ece"]) for c in cbs])),
            "hard_brier_mean": float(np.mean([c.get("hard_brier", c["brier"]) for c in cbs])),
            "hard_auroc_mean": float(np.mean([c.get("hard_auroc", c["auroc"]) for c in cbs])),
            "fit_time_mean": float(np.mean(fits)),
            "stability": stab,
        }
        if lams and lams[0]:
            entry["lambdas_mean"] = {k: float(np.mean([d[k] for d in lams])) for k in CONSTRAINT_NAMES}

        if m_name != ref_baseline and ref_baseline in method_runs:
            sig = paired_significance_test(rks[0], method_runs[ref_baseline][0][0])
            entry["sig_vs_vanilla"] = sig
        if m_name == "SHACL-Cal" and "HardFilter" in method_runs:
            entry["sig_vs_hardfilter"] = paired_significance_test(rks[0], method_runs["HardFilter"][0][0])

        summary[m_name] = entry
    return summary


# PHASE 1: Main Benchmark (5 Regimes x 4 Backbones x 3 Seeds)
def run_phase1() -> Dict:
    out_path = os.path.join(RES_DIR, "phase1_main.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    ds_list = ["Yago14k", "FB15k187", "NELL-995+", "NELL-995+_10_30_10", "DBpedia77k"]
    stores: Dict[str, Tuple[SchemaKGDataset, SHACLViolationStore, float]] = {}

    for ds_name in ds_list:
        print(f"\n[Phase 1] Loading {ds_name} and extracting SHACL constraints...", flush=True)
        ds = load_dataset(ds_name)
        t0 = time.time()
        store = extract_shacl_violations(ds)
        t_ext = time.time() - t0
        stores[ds_name] = (ds, store, t_ext)
        print(f"  {ds_name}: |E|={ds.num_entities}, |R|={ds.num_relations}, shacl_time={t_ext:.2f}s, stats={store.stats}", flush=True)

        if ds_name not in results:
            results[ds_name] = {"dataset_stats": {
                "entities": ds.num_entities,
                "relations": ds.num_relations,
                "classes": ds.num_classes,
                "train": int(len(ds.train)),
                "valid": int(len(ds.valid)),
                "test": int(len(ds.test)),
                "shacl_extract_time": t_ext,
                **store.stats,
            }, "models": {}}

        for model_name in BACKBONES:
            if model_name in results[ds_name]["models"]:
                print(f"  [Skip cached] {ds_name} | {model_name}", flush=True)
                continue

            method_runs: Dict[str, List] = {m: [] for m in ["Vanilla", "Platt", "Isotonic", "HardFilter", "SHACL-Cal"]}
            train_times = []
            for seed in SEEDS:
                model, t_tr = get_or_train_model(ds, model_name, seed, sem_loss=False)
                train_times.append(t_tr)
                cals = [
                    VanillaCalibrator(),
                    PlattCalibrator(relation_aware=False),
                    IsotonicCalibrator(),
                    HardTypeFilterCalibrator(),
                    SHACLCal("SHACL-Cal"),
                ]
                bs = 128 if ds.num_entities > 50000 else 256
                res = eval_single_setting(model, ds, store, cals, seed=seed, eval_batch_size=bs)
                for m_name, tup in res.items():
                    method_runs[m_name].append(tup)
                r_v, c_v, _, _ = res["Vanilla"]
                r_h, c_h, _, _ = res["HardFilter"]
                r_s, c_s, _, _ = res["SHACL-Cal"]
                print(
                    f"  [{ds_name} | {model_name} | s={seed} | tr={t_tr:.1f}s] "
                    f"Van(MRR={r_v.mrr:.4f},Sem10={r_v.sem10:.4f},ECE={c_v['ece']:.4f}) | "
                    f"Hard(MRR={r_h.mrr:.4f},Sem10={r_h.sem10:.4f},ECE={c_h['ece']:.4f}) | "
                    f"SHACL(MRR={r_s.mrr:.4f},Sem10={r_s.sem10:.4f},ECE={c_s['ece']:.4f},AUC={c_s['auroc']:.4f})",
                    flush=True,
                )

            summary = summarize_across_seeds(method_runs)
            summary["_train_time_mean"] = float(np.mean(train_times))
            results[ds_name]["models"][model_name] = summary
            save_json(out_path, results)

            st_v = summary["Vanilla"]["stability"]
            st_s = summary["SHACL-Cal"]["stability"]
            print(
                f"  >>> {ds_name} | {model_name} Stability: "
                f"Van(J@1={st_v['jaccard1']:.4f},J@10={st_v['jaccard10']:.4f},RBO={st_v['rbo10']:.4f}) -> "
                f"SHACL(J@1={st_s['jaccard1']:.4f},J@10={st_s['jaccard10']:.4f},RBO={st_s['rbo10']:.4f})",
                flush=True,
            )

    return results


# PHASE 2: Comparison & Synergy with Sem-Loss (Hubert et al., ESWC 2024)
def run_phase2() -> Dict:
    out_path = os.path.join(RES_DIR, "phase2_semloss.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for ds_name in ["FB15k187", "NELL-995+"]:
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        if ds_name not in results:
            results[ds_name] = {}

        for model_name in BACKBONES:
            if model_name in results[ds_name]:
                print(f"[Phase 2 Skip cached] {ds_name} | {model_name}", flush=True)
                continue

            runs_map: Dict[str, List] = {"SemLoss": [], "SemLoss+Platt": [], "SemLoss+SHACL-Cal": []}
            train_times = []
            for seed in SEEDS:
                model, t_tr = get_or_train_model(ds, model_name, seed, sem_loss=True)
                train_times.append(t_tr)
                cals = [
                    VanillaCalibrator(),
                    PlattCalibrator(relation_aware=False),
                    SHACLCal("SHACL-Cal"),
                ]
                bs = 128 if ds.num_entities > 50000 else 256
                res = eval_single_setting(model, ds, store, cals, seed=seed, eval_batch_size=bs)
                runs_map["SemLoss"].append(res["Vanilla"])
                runs_map["SemLoss+Platt"].append(res["Platt"])
                runs_map["SemLoss+SHACL-Cal"].append(res["SHACL-Cal"])

                r1, c1, _, _ = res["Vanilla"]
                r2, c2, _, _ = res["SHACL-Cal"]
                print(
                    f"  [Phase 2 | {ds_name} | {model_name} | s={seed} | tr={t_tr:.1f}s] "
                    f"SemLoss(MRR={r1.mrr:.4f},Sem10={r1.sem10:.4f},ECE={c1['ece']:.4f}) -> "
                    f"+SHACL-Cal(MRR={r2.mrr:.4f},Sem10={r2.sem10:.4f},ECE={c2['ece']:.4f},AUC={c2['auroc']:.4f})",
                    flush=True,
                )

            summary = summarize_across_seeds(runs_map, ref_baseline="SemLoss")
            summary["_train_time_mean"] = float(np.mean(train_times))
            results[ds_name][model_name] = summary
            save_json(out_path, results)

    return results


# Phase 3: Component ablation study
def run_phase3() -> Dict:
    out_path = os.path.join(RES_DIR, "phase3_ablation.json")
    if os.path.exists(out_path):
        print("[Phase 3] Loaded cached results.", flush=True)
        return json.load(open(out_path))

    results = {}
    ablation_specs = [
        ("Full",          [0, 1, 2, 3, 4], True),
        ("w/o_Explicit",  [1, 2, 3, 4],    True),
        ("w/o_SoftType",  [0, 2, 3, 4],    True),
        ("w/o_Signature", [0, 1, 3, 4],    True),
        ("w/o_Card",      [0, 1, 2, 4],    True),
        ("w/o_Disjoint",  [0, 1, 2, 3],    True),
        ("ExplicitOnly",  [0],             True),
        ("GlobalCal",     [0, 1, 2, 3, 4], False),
    ]

    for ds_name in ["FB15k187", "NELL-995+", "NELL-995+_10_30_10"]:
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        results[ds_name] = {}

        for model_name in ["ComplEx", "RotatE"]:
            runs_map: Dict[str, List] = {name: [] for name, _, _ in ablation_specs}
            for seed in SEEDS:
                model, _ = get_or_train_model(ds, model_name, seed, sem_loss=False)
                cals = [SHACLCal(name=n, active_indices=idxs, relation_aware=ra) for n, idxs, ra in ablation_specs]
                bs = 128 if ds.num_entities > 50000 else 256
                res = eval_single_setting(model, ds, store, cals, seed=seed, eval_batch_size=bs)
                for n, _, _ in ablation_specs:
                    runs_map[n].append(res[n])
            summary = summarize_across_seeds(runs_map, ref_baseline="Full")
            results[ds_name][model_name] = summary
            print(f"[Phase 3] {ds_name} | {model_name}:", flush=True)
            for n, _, _ in ablation_specs:
                s = summary[n]
                print(f"    {n:14s} | MRR={s['mrr_mean']:.4f} Sem@10={s['sem10_mean']:.4f} ECE={s['ece_mean']:.4f} NLL={s['nll_mean']:.4f} AUC={s['auroc_mean']:.4f}", flush=True)

    save_json(out_path, results)
    return results


# PHASE 4: Controlled Schema-Incompleteness Stress Tests on FB15k187
def run_phase4() -> Dict:
    out_path = os.path.join(RES_DIR, "phase4_stress.json")
    if os.path.exists(out_path):
        print("[Phase 4] Loaded cached results.", flush=True)
        return json.load(open(out_path))

    base_ds = load_dataset("FB15k187")
    results = {"entity_type_drop": {}, "rel_sig_drop": {}}

    # Sweep 1: Entity Type Missingness
    for rate in [0.0, 0.25, 0.50, 0.75, 0.90]:
        key = f"{int(rate*100)}"
        ds_m = make_masked_schema_variant(base_ds, entity_type_drop_rate=rate, rel_sig_drop_rate=0.0, seed=42)
        store_m = extract_shacl_violations(ds_m)
        results["entity_type_drop"][key] = {}
        for model_name in ["ComplEx", "RotatE"]:
            runs_map: Dict[str, List] = {m: [] for m in ["Vanilla", "HardFilter", "SHACL-Cal"]}
            for seed in SEEDS:
                model, _ = get_or_train_model(base_ds, model_name, seed, sem_loss=False)
                cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
                res = eval_single_setting(model, ds_m, store_m, cals, seed=seed, eval_batch_size=256)
                for m in runs_map:
                    runs_map[m].append(res[m])
            summary = summarize_across_seeds(runs_map)
            results["entity_type_drop"][key][model_name] = summary
            print(
                f"[Phase 4 EntDrop={key}% | {model_name}] "
                f"Hard(MRR={summary['HardFilter']['mrr_mean']:.4f},Sem10={summary['HardFilter']['sem10_mean']:.4f},NLL={summary['HardFilter']['nll_mean']:.4f}) | "
                f"SHACL(MRR={summary['SHACL-Cal']['mrr_mean']:.4f},Sem10={summary['SHACL-Cal']['sem10_mean']:.4f},NLL={summary['SHACL-Cal']['nll_mean']:.4f})",
                flush=True,
            )

    # Sweep 2: Relation Domain/Range Signature Missingness
    for rate in [0.0, 0.25, 0.50, 0.75, 1.00]:
        key = f"{int(rate*100)}"
        ds_m = make_masked_schema_variant(base_ds, entity_type_drop_rate=0.0, rel_sig_drop_rate=rate, seed=42)
        store_m = extract_shacl_violations(ds_m)
        results["rel_sig_drop"][key] = {}
        for model_name in ["ComplEx", "RotatE"]:
            runs_map = {m: [] for m in ["Vanilla", "HardFilter", "SHACL-Cal"]}
            for seed in SEEDS:
                model, _ = get_or_train_model(base_ds, model_name, seed, sem_loss=False)
                cals = [VanillaCalibrator(), HardTypeFilterCalibrator(), SHACLCal("SHACL-Cal")]
                res = eval_single_setting(model, ds_m, store_m, cals, seed=seed, eval_batch_size=256)
                for m in runs_map:
                    runs_map[m].append(res[m])
            summary = summarize_across_seeds(runs_map)
            results["rel_sig_drop"][key][model_name] = summary
            print(
                f"[Phase 4 RelDrop={key}% | {model_name}] "
                f"Hard(MRR={summary['HardFilter']['mrr_mean']:.4f},Sem10={summary['HardFilter']['sem10_mean']:.4f},NLL={summary['HardFilter']['nll_mean']:.4f}) | "
                f"SHACL(MRR={summary['SHACL-Cal']['mrr_mean']:.4f},Sem10={summary['SHACL-Cal']['sem10_mean']:.4f},NLL={summary['SHACL-Cal']['nll_mean']:.4f})",
                flush=True,
            )

    save_json(out_path, results)
    return results


# PHASE 5: W3C SHACL (pyshacl) Conformance, Latency & Qualitative Case Studies
def run_phase5() -> Dict:
    out_path = os.path.join(RES_DIR, "phase5_pyshacl_cases.json")
    results = {"pyshacl": {}, "reliability_bins": {}, "case_studies": []}

    shapes_dir = os.path.join(RES_DIR, "shapes")
    os.makedirs(shapes_dir, exist_ok=True)

    for ds_name in ["Yago14k", "FB15k187", "NELL-995+", "DBpedia77k"]:
        ds = load_dataset(ds_name)
        store = extract_shacl_violations(ds)
        ttl_path = os.path.join(shapes_dir, f"{ds_name.lower()}_shapes.ttl")
        shapes_g = compile_shacl_shapes_graph(ds, store, output_ttl_path=ttl_path)

        model, _ = get_or_train_model(ds, "RotatE", 42, sem_loss=False)
        val_triples = ds.valid if len(ds.valid) <= 5000 else ds.valid[:5000]
        val_b = build_calibration_batch(model, ds, store, val_triples, 2, 2, seed=42)
        test_sub = ds.test[:200]

        van = VanillaCalibrator().fit(val_b, ds, store)
        shc = SHACLCal("SHACL-Cal").fit(val_b, ds, store)

        rk_v = evaluate_ranking_and_semantics(model, van, ds, store, test_sub, batch_size=128)
        rk_s = evaluate_ranking_and_semantics(model, shc, ds, store, test_sub, batch_size=128)

        # Evaluate top-3 tail predictions across 100 test queries (= 300 RDF triples) with pyshacl
        van_triples = [
            (int(test_sub[i, 0]), int(test_sub[i, 1]), int(rk_v.top10_tail[i, k]))
            for i in range(min(100, len(test_sub)))
            for k in range(3)
        ]
        shc_triples = [
            (int(test_sub[i, 0]), int(test_sub[i, 1]), int(rk_s.top10_tail[i, k]))
            for i in range(min(100, len(test_sub)))
            for k in range(3)
        ]
        rep_v = validate_predictions_with_pyshacl(ds, shapes_g, van_triples, use_eval_types=True)
        rep_s = validate_predictions_with_pyshacl(ds, shapes_g, shc_triples, use_eval_types=True)

        results["pyshacl"][ds_name] = {
            "num_shape_triples": len(shapes_g),
            "ttl_path": ttl_path,
            "num_checked_predictions": len(van_triples),
            "vanilla": rep_v,
            "shacl_cal": rep_s,
        }
        print(
            f"[Phase 5 pyshacl | {ds_name}] Shapes={len(shapes_g)} triples | "
            f"Vanilla viol={rep_v['violations']:.0f} (conf={rep_v['conformance_rate']:.3f}) -> "
            f"SHACL-Cal viol={rep_s['violations']:.0f} (conf={rep_s['conformance_rate']:.3f})",
            flush=True,
        )

        # Save reliability diagram bin statistics on FB15k187 and NELL-995+ for plotting
        if ds_name in ("FB15k187", "NELL-995+"):
            cal_test = build_calibration_batch(model, ds, store, ds.test[:3000], 2, 2, seed=999)
            platt = PlattCalibrator(False).fit(val_b, ds, store)
            hard = HardTypeFilterCalibrator().fit(val_b, ds, store)
            bin_data = {}
            for cname, cal in [("Vanilla", van), ("Platt", platt), ("HardFilter", hard), ("SHACL-Cal", shc)]:
                p = np.clip(cal.predict_proba_batch(cal_test), 0.0, 1.0)
                y = cal_test.labels
                n_pos = float((y == 1).sum())
                n_neg = float((y == 0).sum())
                sw = np.where(y > 0.5, 1.0, n_pos / max(1.0, n_neg))
                bins = np.linspace(0, 1, 11)
                confs, accs, fracs = [], [], []
                for bi in range(10):
                    m = (p >= bins[bi]) & (p <= bins[bi + 1] if bi == 9 else p < bins[bi + 1])
                    if m.any():
                        ws = float(sw[m].sum())
                        confs.append(float(np.sum(sw[m] * p[m]) / ws))
                        accs.append(float(np.sum(sw[m] * y[m]) / ws))
                        fracs.append(ws / float(sw.sum()))
                    else:
                        confs.append(None); accs.append(None); fracs.append(0.0)
                bin_data[cname] = {"confs": confs, "accs": accs, "fracs": fracs}
            results["reliability_bins"][ds_name] = bin_data

        # Extract human-readable case studies from NELL-995+ & DBpedia77k (clean readable entity/rel URIs)
        if ds_name in ("NELL-995+", "DBpedia77k"):
            id2ent = {v: k for k, v in ds.ent2id.items()}
            id2rel = {v: k for k, v in ds.rel2id.items()}
            id2cls = {v: k for k, v in ds.class2id.items()}
            found = 0
            for i in range(len(test_sub)):
                if found >= 3:
                    break
                # Pick examples where Vanilla top-1 was semantically invalid AND wrong, while SHACL-Cal gets rank 1
                if rk_v.ranks_tail[i] > 5 and rk_s.ranks_tail[i] == 1 and rk_v.sem10_tail[i] < 0.7:
                    h, r, t = int(test_sub[i, 0]), int(test_sub[i, 1]), int(test_sub[i, 2])
                    v_top3 = [id2ent.get(int(e), str(e)) for e in rk_v.top10_tail[i, :3]]
                    s_top3 = [id2ent.get(int(e), str(e)) for e in rk_s.top10_tail[i, :3]]
                    ran_names = [id2cls.get(c, str(c)) for c in ds.eval_rel_ran.get(r, set())]
                    results["case_studies"].append({
                        "dataset": ds_name,
                        "head": id2ent.get(h, str(h)),
                        "relation": id2rel.get(r, str(r)),
                        "true_tail": id2ent.get(t, str(t)),
                        "expected_range": ran_names,
                        "vanilla_rank": int(rk_v.ranks_tail[i]),
                        "shacl_rank": int(rk_s.ranks_tail[i]),
                        "vanilla_top3": v_top3,
                        "shacl_top3": s_top3,
                    })
                    found += 1

    save_json(out_path, results)
    return results


if __name__ == "__main__":
    t_all = time.time()
    print("=== Starting Full SHACL-Cal ESWC 2027 Experimental Suite ===", flush=True)
    run_phase1()
    run_phase2()
    run_phase3()
    run_phase4()
    run_phase5()
    print(f"\n=== ALL 5 PHASES COMPLETE in {(time.time()-t_all)/60.0:.2f} minutes ===", flush=True)
