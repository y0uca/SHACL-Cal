"""Unified loader for ESWC / Semantic Web schema-enriched Knowledge Graph benchmarks.

Supports:
  - FB15k187, Yago14k, DBpedia77k (Hubert et al., ESWC 2024)
  - NELL-995+, NELL-995+_10_30_10 (Robert et al., ANSyA@ECAI 2025)
  - Controlled synthetic schema-masking stress tests (masking entity types or dom/ran).
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


RAW_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "raw",
)


def _to_int_set(v) -> Set[int]:
    if v is None:
        return set()
    if isinstance(v, (set, list, tuple)):
        return {int(x) for x in v}
    return {int(v)}


def _read_triples(fp: str) -> np.ndarray:
    triples: List[Tuple[int, int, int]] = []
    with open(fp, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    start = 1 if (lines and len(lines[0].split()) == 1 and lines[0].isdigit()) else 0
    for line in lines[start:]:
        a, b, c = map(int, line.split()[:3])
        triples.append((a, b, c))
    return np.asarray(triples, dtype=np.int64)


@dataclass
class SchemaKGDataset:
    name: str
    num_entities: int
    num_relations: int
    num_classes: int
    train: np.ndarray  # (N_tr, 3) -> (h, r, t)
    valid: np.ndarray  # (N_va, 3)
    test: np.ndarray   # (N_te, 3)
    ent2id: Dict[str, int]
    rel2id: Dict[str, int]
    class2id: Dict[str, int]
    # Visible schema available to models at train/cal/test time
    ent_types: Dict[int, Set[int]]       # eid -> set of class ids (closure-inferred)
    rel_dom: Dict[int, Set[int]]         # rid -> set of domain class ids
    rel_ran: Dict[int, Set[int]]         # rid -> set of range class ids
    # Ground-truth schema used ONLY for Sem@K evaluation (differs for masked benchmarks)
    eval_ent_types: Dict[int, Set[int]]
    eval_rel_dom: Dict[int, Set[int]]
    eval_rel_ran: Dict[int, Set[int]]
    # Precomputed boolean masks for fast GPU Sem@K & filtering:
    # eval_dom_mask[r, e] = True iff entity e satisfies ground-truth domain of r
    # eval_ran_mask[r, e] = True iff entity e satisfies ground-truth range of r
    all_true_hr: Dict[Tuple[int, int], Set[int]]
    all_true_tr: Dict[Tuple[int, int], Set[int]]
    train_hr: Dict[Tuple[int, int], Set[int]]
    train_tr: Dict[Tuple[int, int], Set[int]]

    def build_conformance_masks(self, use_eval_schema: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (dom_ok, ran_ok, has_dom, has_ran) boolean arrays.

        dom_ok: (|R|, |E|) True if e conforms to dom(r) (or dom(r) is empty)
        ran_ok: (|R|, |E|) True if e conforms to ran(r) (or ran(r) is empty)
        has_dom: (|R|,) True if r has non-empty domain
        has_ran: (|R|,) True if r has non-empty range
        """
        et = self.eval_ent_types if use_eval_schema else self.ent_types
        rd = self.eval_rel_dom if use_eval_schema else self.rel_dom
        rr = self.eval_rel_ran if use_eval_schema else self.rel_ran

        # Build class -> entity list
        cls2ents: Dict[int, List[int]] = {}
        for e, cs in et.items():
            if 0 <= e < self.num_entities:
                for c in cs:
                    cls2ents.setdefault(c, []).append(e)

        dom_ok = np.zeros((self.num_relations, self.num_entities), dtype=bool)
        ran_ok = np.zeros((self.num_relations, self.num_entities), dtype=bool)
        has_dom = np.zeros(self.num_relations, dtype=bool)
        has_ran = np.zeros(self.num_relations, dtype=bool)

        for r in range(self.num_relations):
            dcs = rd.get(r, set())
            if dcs:
                has_dom[r] = True
                for c in dcs:
                    ents = cls2ents.get(c)
                    if ents:
                        dom_ok[r, ents] = True
            else:
                dom_ok[r, :] = True

            rcs = rr.get(r, set())
            if rcs:
                has_ran[r] = True
                for c in rcs:
                    ents = cls2ents.get(c)
                    if ents:
                        ran_ok[r, ents] = True
            else:
                ran_ok[r, :] = True

        return dom_ok, ran_ok, has_dom, has_ran


def _build_filter_dicts(train: np.ndarray, valid: np.ndarray, test: np.ndarray):
    all_hr: Dict[Tuple[int, int], Set[int]] = {}
    all_tr: Dict[Tuple[int, int], Set[int]] = {}
    train_hr: Dict[Tuple[int, int], Set[int]] = {}
    train_tr: Dict[Tuple[int, int], Set[int]] = {}
    for h, r, t in train:
        h, r, t = int(h), int(r), int(t)
        train_hr.setdefault((h, r), set()).add(t)
        train_tr.setdefault((t, r), set()).add(h)
        all_hr.setdefault((h, r), set()).add(t)
        all_tr.setdefault((t, r), set()).add(h)
    for arr in (valid, test):
        for h, r, t in arr:
            h, r, t = int(h), int(r), int(t)
            all_hr.setdefault((h, r), set()).add(t)
            all_tr.setdefault((t, r), set()).add(h)
    return all_hr, all_tr, train_hr, train_tr


def load_dataset(name: str, eval_schema_from: Optional[str] = None) -> SchemaKGDataset:
    """Load one of: FB15k187, Yago14k, DBpedia77k, NELL-995+, NELL-995+_10_30_10."""
    hbt_root = os.path.join(RAW_BASE, "semantic-lossfunc", "semantic-lossfunc-master", "datasets")
    wim_root = os.path.join(RAW_BASE, "wimmics-enriched", "semantically-enriched-link-prediction-datasets-main")

    if name in ("FB15k187", "Yago14k", "DBpedia77k"):
        path = os.path.join(hbt_root, name)
        fmt = "hbt"
    elif name in ("NELL-995+", "NELL-995+_10_30_10", "DB100k+", "YAGO3-10+"):
        path = os.path.join(wim_root, name)
        fmt = "wim"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    p = os.path.join(path, "pickle")
    ent2id = pickle.load(open(os.path.join(p, "ent2id.pkl"), "rb"))
    rel2id = pickle.load(open(os.path.join(p, "rel2id.pkl"), "rb"))
    class2id = pickle.load(open(os.path.join(p, "class2id.pkl"), "rb"))

    if fmt == "hbt":
        raw_inst = pickle.load(open(os.path.join(p, "instype_all.pkl"), "rb"))
        raw_dom = pickle.load(open(os.path.join(p, "r2id2dom2id.pkl"), "rb"))
        raw_ran = pickle.load(open(os.path.join(p, "r2id2range2id.pkl"), "rb"))
    else:
        raw_inst = pickle.load(open(os.path.join(p, "inst_type_all.pkl"), "rb"))
        raw_dom = pickle.load(open(os.path.join(p, "rid2domid.pkl"), "rb"))
        raw_ran = pickle.load(open(os.path.join(p, "rid2rangeid.pkl"), "rb"))

    ent_types = {int(k): _to_int_set(v) for k, v in raw_inst.items()}
    rel_dom = {int(k): _to_int_set(v) for k, v in raw_dom.items()}
    rel_ran = {int(k): _to_int_set(v) for k, v in raw_ran.items()}

    train = _read_triples(os.path.join(path, "train2id.txt"))
    valid = _read_triples(os.path.join(path, "valid2id.txt"))
    test = _read_triples(os.path.join(path, "test2id.txt"))

    all_hr, all_tr, train_hr, train_tr = _build_filter_dicts(train, valid, test)

    if eval_schema_from is None and name == "NELL-995+_10_30_10":
        eval_schema_from = "NELL-995+"

    if eval_schema_from is not None:
        ref = load_dataset(eval_schema_from, eval_schema_from=None)
        eval_ent_types = ref.ent_types
        eval_rel_dom = ref.rel_dom
        eval_rel_ran = ref.rel_ran
    else:
        eval_ent_types = ent_types
        eval_rel_dom = rel_dom
        eval_rel_ran = rel_ran

    return SchemaKGDataset(
        name=name,
        num_entities=len(ent2id),
        num_relations=len(rel2id),
        num_classes=len(class2id),
        train=train,
        valid=valid,
        test=test,
        ent2id=ent2id,
        rel2id=rel2id,
        class2id=class2id,
        ent_types=ent_types,
        rel_dom=rel_dom,
        rel_ran=rel_ran,
        eval_ent_types=eval_ent_types,
        eval_rel_dom=eval_rel_dom,
        eval_rel_ran=eval_rel_ran,
        all_true_hr=all_hr,
        all_true_tr=all_tr,
        train_hr=train_hr,
        train_tr=train_tr,
    )


def make_masked_schema_variant(
    ds: SchemaKGDataset,
    entity_type_drop_rate: float = 0.0,
    rel_sig_drop_rate: float = 0.0,
    seed: int = 42,
) -> SchemaKGDataset:
    """Create a controlled schema-incomplete variant keeping ground-truth eval schema intact."""
    rng = np.random.default_rng(seed)

    new_ent_types: Dict[int, Set[int]] = {}
    for e, cs in ds.ent_types.items():
        if entity_type_drop_rate > 0.0 and rng.random() < entity_type_drop_rate:
            new_ent_types[e] = set()
        else:
            new_ent_types[e] = set(cs)

    new_rel_dom: Dict[int, Set[int]] = {}
    new_rel_ran: Dict[int, Set[int]] = {}
    for r in range(ds.num_relations):
        if rel_sig_drop_rate > 0.0 and rng.random() < rel_sig_drop_rate:
            new_rel_dom[r] = set()
        else:
            new_rel_dom[r] = set(ds.rel_dom.get(r, set()))
        if rel_sig_drop_rate > 0.0 and rng.random() < rel_sig_drop_rate:
            new_rel_ran[r] = set()
        else:
            new_rel_ran[r] = set(ds.rel_ran.get(r, set()))

    return SchemaKGDataset(
        name=f"{ds.name}_mask_et{int(entity_type_drop_rate*100)}_rs{int(rel_sig_drop_rate*100)}",
        num_entities=ds.num_entities,
        num_relations=ds.num_relations,
        num_classes=ds.num_classes,
        train=ds.train,
        valid=ds.valid,
        test=ds.test,
        ent2id=ds.ent2id,
        rel2id=ds.rel2id,
        class2id=ds.class2id,
        ent_types=new_ent_types,
        rel_dom=new_rel_dom,
        rel_ran=new_rel_ran,
        eval_ent_types=ds.eval_ent_types,
        eval_rel_dom=ds.eval_rel_dom,
        eval_rel_ran=ds.eval_rel_ran,
        all_true_hr=ds.all_true_hr,
        all_true_tr=ds.all_true_tr,
        train_hr=ds.train_hr,
        train_tr=ds.train_tr,
    )
