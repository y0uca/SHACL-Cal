# SHACL-Cal

Official implementation, exported W3C SHACL shapes graphs, and experimental logs for:

**SHACL-Cal: Post-Hoc Lagrangian Calibration and Neuro-Symbolic Reranking for Semantically Valid, Calibrated, and Stable Knowledge Graph Link Prediction**

## Overview

`SHACL-Cal` is a zero-retraining post-hoc framework for transductive Knowledge Graph Embedding Models (KGEMs). Given a frozen KGEM (`TransE`, `DistMult`, `ComplEx`, `RotatE`), a training graph, and a (possibly incomplete or noisy) ontological schema, it compiles:

- Two directly serializable W3C SHACL shapes (`v_exp`: OWA-aware explicit `sh:class`; `v_card`: functional/inverse-functional `sh:maxCount`), exported to `.ttl` and auditable via `pyshacl`;
- Three graph-mined, SHACL-inspired continuous soft energies (`v_soft`: Empirical-Bayes fine-grained class profiles; `v_sig`: leave-one-relation-out property neighborhood signatures; `v_disj`: explicit-class-gated empirical class disjointness).

Non-negative multipliers and relation-aware calibration scales are fitted on validation triples in <= 1.3 s via a two-stage objective (regularized BCE + pairwise ranking followed by order-preserving temperature rescaling).

## Repository Structure

```text
src/
  datasets.py          # Loaders for Yago14k, FB15k187, DBpedia77k, NELL-995+, NELL-Mask, DB100k+
  kge_models.py        # TransE, DistMult, ComplEx, RotatE + training-time Sem-Loss
  shacl_engine.py      # One-sided SHACL violation energies, .ttl compiler, pyshacl audit
  calibrators.py       # Vanilla, Platt, Rel-Platt, Isotonic, HardFilter, SHACL-Cal
  metrics.py           # Filtered MRR/Hits@K, Sem@K, ECE/Brier/NLL/AUROC, RBO@10/J@10
scripts/
  run_all_experiments.py              # Core 5-phase evaluation (Sem-Loss, ablations, stress, pyshacl)
  run_dami_upgrade.py                 # 6-benchmark evaluation (incl. DB100k+), selective prediction, sensitivity
  run_dami_p1_revisions.py            # 4-stage norm ablation, Stat-Rule, Pareto sweeps, Yago14k stress, 5-seed stability
  run_dami_jackknife_and_pyshacl.py   # Leave-one-seed-out Jackknife U-statistic CIs (df=4) and NELL-Mask pyshacl
  run_dami_ablation_gated_and_audit.py# Gated NELL-Mask ablation and 2-backbone DB100k+ sampling audit
  generate_dami_figures.py            # Regenerate all data figures
  plot_architecture.py                # Regenerate architecture diagram
results/
  *.json                              # Per-seed and per-pair experimental logs
  shapes/*.ttl                        # Compiled W3C SHACL Turtle shapes graphs
```

## Setup

```bash
pip install -r requirements.txt
```

## Datasets

Place the six public schema-enriched KG benchmarks under `data/`:

- `Yago14k`, `FB15k187`, `DBpedia77k`: from Hubert et al. (ESWC 2024, *Sem-Loss*).
- `NELL-995+`, `NELL-995+_10_30_10` (`NELL-Mask`), `DB100k+`: from Robert et al. (ANSyA @ ECAI 2025).

## Reproducing Experiments

```bash
# Main 6-benchmark evaluation, selective prediction, and sensitivity
python scripts/run_dami_upgrade.py

# Sem-Loss comparison, FB15k187 stress tests, and pyshacl case studies
python scripts/run_all_experiments.py

# Normalization/Stat-Rule ablations, Pareto sweeps, Yago14k stress, and 5-seed stability
python scripts/run_dami_p1_revisions.py

# Leave-one-seed-out Jackknife 95% CIs (df=4) and NELL-Mask pyshacl audit
python scripts/run_dami_jackknife_and_pyshacl.py

# Gated NELL-Mask ablation and DB100k+ sampling audit (ComplEx & RotatE)
python scripts/run_dami_ablation_gated_and_audit.py
```

All precomputed experimental logs (`results/*.json`) and compiled W3C SHACL shapes graphs (`results/shapes/*.ttl`) are included in this repository for direct verification.
