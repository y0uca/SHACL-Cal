"""SHACL-Cal Constraint Extraction Engine and W3C SHACL Turtle Compiler/Validator.

Extracts 5 interpretable, W3C SHACL-aligned constraint violation energies strictly from
the declared schema S and the training graph T_train (zero validation/test leakage):
  0. v_explicit  : Explicit sh:class violation from rdfs:domain / rdfs:range (OWA-aware: 0 / 0.5 / 1)
  1. v_soft_type : Induced Empirical-Bayes fine-grained sh:class compatibility violation
  2. v_sig       : Cross-relation sh:PropertyShape neighborhood signature violation
  3. v_card      : Functional / inverse-functional sh:maxCount cardinality violation
  4. v_disj      : Empirical sh:not / owl:disjointWith class-disjointness violation

Also serializes compiled SHACL Shapes Graphs to standard W3C Turtle (.ttl) via rdflib
and independently verifies predicted RDF subgraphs with pyshacl.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, URIRef, XSD
import pyshacl

from datasets import SchemaKGDataset


CONSTRAINT_NAMES = [
    "v_explicit",
    "v_soft_type",
    "v_sig",
    "v_card",
    "v_disj",
]


@dataclass
class SHACLViolationStore:
    """Precomputed (|R|, |E|, M) float32 SHACL violation energy tensors for head & tail queries."""
    v_head: np.ndarray  # (|R|, |E|, 5) float32 in [0, 1]
    v_tail: np.ndarray  # (|R|, |E|, 5) float32 in [0, 1]
    # Metadata for W3C SHACL serialization & diagnostics
    func_score: np.ndarray       # (|R|,) functionality phi_func(r)
    inv_func_score: np.ndarray   # (|R|,) inverse-functionality phi_inv(r)
    max_out_card: np.ndarray     # (|R|,) 95th-percentile out-cardinality
    max_in_card: np.ndarray      # (|R|,) 95th-percentile in-cardinality
    disjoint_pairs: List[Tuple[int, int]]
    soft_dom_top: Dict[int, List[Tuple[int, float]]]
    soft_ran_top: Dict[int, List[Tuple[int, float]]]
    stats: Dict[str, float]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def extract_shacl_violations(
    ds: SchemaKGDataset,
    owa_unknown_penalty: float = 0.25,
    dirichlet_gamma: float = 5.0,
    lift_scale: float = 2.0,
    pmi_scale: float = 1.5,
    func_threshold: float = 0.90,
    disjoint_min_support: int = 25,
    disjoint_max_jaccard: float = 0.002,
) -> SHACLViolationStore:
    """Compile the 5 one-sided SHACL violation energy tensors strictly from ds.train + visible schema.

    Every violation component follows W3C SHACL semantics:
      v_m = 0.0 for conformant candidates (zero distortion among schema-valid entities),
      v_m in (0, 1] strictly proportional to constraint violation severity.
    """
    E = ds.num_entities
    R = ds.num_relations
    train = ds.train

    # Map arbitrary class IDs to contiguous indices 0..C-1
    all_cids: Set[int] = set()
    for cs in ds.ent_types.values():
        all_cids.update(cs)
    for cs in ds.rel_dom.values():
        all_cids.update(cs)
    for cs in ds.rel_ran.values():
        all_cids.update(cs)
    cid_list = sorted(all_cids)
    cid2idx = {c: i for i, c in enumerate(cid_list)}
    C = len(cid_list)

    # Entity -> contiguous class indices, and class -> entity array
    ent_cidx: List[List[int]] = [[] for _ in range(E)]
    cls_ents: List[List[int]] = [[] for _ in range(C)]
    has_type = np.zeros(E, dtype=bool)
    for e, cs in ds.ent_types.items():
        if 0 <= e < E and cs:
            idxs = [cid2idx[c] for c in cs if c in cid2idx]
            if idxs:
                ent_cidx[e] = idxs
                has_type[e] = True
                for ci in idxs:
                    cls_ents[ci].append(e)

    cls_counts = np.array([len(lst) for lst in cls_ents], dtype=np.float64)
    n_typed = max(1, int(has_type.sum()))
    cls_prior = (cls_counts + 1.0) / (n_typed + 2.0)  # global P(c)

    # 0. Explicit sh:class (rdfs:domain / rdfs:range) - OWA-aware
    v_exp_h = np.zeros((R, E), dtype=np.float32)
    v_exp_t = np.zeros((R, E), dtype=np.float32)
    untyped_mask = ~has_type

    for r in range(R):
        dcs = [cid2idx[c] for c in ds.rel_dom.get(r, set()) if c in cid2idx]
        if dcs:
            row = np.ones(E, dtype=np.float32)
            row[untyped_mask] = owa_unknown_penalty
            for ci in dcs:
                if cls_ents[ci]:
                    row[cls_ents[ci]] = 0.0
            v_exp_h[r] = row

        rcs = [cid2idx[c] for c in ds.rel_ran.get(r, set()) if c in cid2idx]
        if rcs:
            row = np.ones(E, dtype=np.float32)
            row[untyped_mask] = owa_unknown_penalty
            for ci in rcs:
                if cls_ents[ci]:
                    row[cls_ents[ci]] = 0.0
            v_exp_t[r] = row

    # 1. Empirical-Bayes fine-grained sh:class soft type profile
    # Count unique head/tail entities per relation in T_train to avoid hub distortion
    rel_h_ents: List[Set[int]] = [set() for _ in range(R)]
    rel_t_ents: List[Set[int]] = [set() for _ in range(R)]
    hr_deg: Dict[Tuple[int, int], int] = defaultdict(int)
    rt_deg: Dict[Tuple[int, int], int] = defaultdict(int)

    for h, r, t in train:
        h_i, r_i, t_i = int(h), int(r), int(t)
        rel_h_ents[r_i].add(h_i)
        rel_t_ents[r_i].add(t_i)
        hr_deg[(h_i, r_i)] += 1
        rt_deg[(r_i, t_i)] += 1

    v_soft_h = np.zeros((R, E), dtype=np.float32)
    v_soft_t = np.zeros((R, E), dtype=np.float32)
    soft_dom_top: Dict[int, List[Tuple[int, float]]] = {}
    soft_ran_top: Dict[int, List[Tuple[int, float]]] = {}

    if C > 0:
        for r in range(R):
            for is_tail, ent_set, target_arr, top_dict in (
                (False, rel_h_ents[r], v_soft_h, soft_dom_top),
                (True, rel_t_ents[r], v_soft_t, soft_ran_top),
            ):
                typed_in_r = [e for e in ent_set if has_type[e]]
                n_r = len(typed_in_r)
                if n_r < 3:
                    continue
                c_cnt = np.zeros(C, dtype=np.float64)
                for e in typed_in_r:
                    for ci in ent_cidx[e]:
                        c_cnt[ci] += 1.0
                # Empirical-Bayes log-lift: positive iff class c is enriched in (r, pos)
                p_c_given_r = (c_cnt + dirichlet_gamma * cls_prior) / (n_r + dirichlet_gamma)
                log_lift = np.log(p_c_given_r / cls_prior)

                top_ci = np.argsort(-log_lift)[:3]
                top_dict[r] = [
                    (cid_list[int(ci)], float(p_c_given_r[ci]))
                    for ci in top_ci
                    if log_lift[ci] > 0.5 and c_cnt[ci] >= 3
                ]

                # One-sided SHACL hinge violation:
                # 0.0 if entity holds ANY compatible class (log_lift >= 0),
                # clamp(-max_lift / lift_scale, 0, 1) when all entity classes have negative log-lift
                max_lift = np.full(E, -1e9, dtype=np.float32)
                for ci in range(C):
                    ents = cls_ents[ci]
                    if ents:
                        val = float(log_lift[ci])
                        np.maximum.at(max_lift, ents, val)
                row = np.full(E, owa_unknown_penalty, dtype=np.float32)
                row[has_type] = np.clip(-max_lift[has_type] / lift_scale, 0.0, 1.0)
                target_arr[r] = row

    # 2. Cross-relation sh:PropertyShape neighborhood signature (v_sig)
    # Each entity e has observed properties in T_train: prop_id in [0, 2R):
    #   prop = r         -> e appeared as head (out-edge of r)
    #   prop = R + r     -> e appeared as tail (in-edge of r)
    P = 2 * R
    ent_props: List[List[int]] = [[] for _ in range(E)]
    prop_ents: List[List[int]] = [[] for _ in range(P)]
    for r in range(R):
        for h_i in rel_h_ents[r]:
            ent_props[h_i].append(r)
            prop_ents[r].append(h_i)
        for t_i in rel_t_ents[r]:
            ent_props[t_i].append(R + r)
            prop_ents[R + r].append(t_i)

    prop_counts = np.array([len(lst) for lst in prop_ents], dtype=np.float64)
    ent_has_prop = np.array([len(lst) > 0 for lst in ent_props], dtype=bool)
    n_active = max(1, int(ent_has_prop.sum()))
    prop_prior = (prop_counts + 1.0) / (n_active + 2.0)

    v_sig_h = np.zeros((R, E), dtype=np.float32)
    v_sig_t = np.zeros((R, E), dtype=np.float32)

    # Precompute entity degree in property space (excluding self-property per query)
    ent_pdeg = np.array([len(lst) for lst in ent_props], dtype=np.float32)

    for r in range(R):
        for self_p, ent_set, target_arr in (
            (r, rel_h_ents[r], v_sig_h),
            (R + r, rel_t_ents[r], v_sig_t),
        ):
            n_r = len(ent_set)
            if n_r < 3:
                continue
            p_cnt = np.zeros(P, dtype=np.float64)
            for e in ent_set:
                for p_id in ent_props[e]:
                    if p_id != self_p:
                        p_cnt[p_id] += 1.0
            p_given_r = (p_cnt + 5.0 * prop_prior) / (n_r + 5.0)
            pmi = np.log(p_given_r / prop_prior)
            pmi[self_p] = 0.0  # Strictly exclude self-relation to prevent leakage/hub bias

            sum_pmi = np.zeros(E, dtype=np.float32)
            cnt_other = ent_pdeg.copy()
            if prop_ents[self_p]:
                cnt_other[prop_ents[self_p]] -= 1.0

            for p_id in range(P):
                if p_id == self_p:
                    continue
                ents = prop_ents[p_id]
                if ents:
                    np.add.at(sum_pmi, ents, float(pmi[p_id]))

            valid_mask = cnt_other > 0
            # One-sided SHACL property-shape violation: 0 when neighborhood is compatible (mean_pmi >= 0)
            row = np.full(E, owa_unknown_penalty, dtype=np.float32)
            mean_pmi = np.zeros(E, dtype=np.float32)
            mean_pmi[valid_mask] = sum_pmi[valid_mask] / cnt_other[valid_mask]
            row[valid_mask] = np.clip(-mean_pmi[valid_mask] / pmi_scale, 0.0, 1.0)
            target_arr[r] = row

    # 3. Functional / inverse-functional sh:maxCount cardinality (v_card)
    func_score = np.zeros(R, dtype=np.float32)
    inv_func_score = np.zeros(R, dtype=np.float32)
    max_out_card = np.ones(R, dtype=np.float32)
    max_in_card = np.ones(R, dtype=np.float32)

    rel_out_degs: List[List[int]] = [[] for _ in range(R)]
    rel_in_degs: List[List[int]] = [[] for _ in range(R)]
    for (h_i, r_i), c in hr_deg.items():
        rel_out_degs[r_i].append(c)
    for (r_i, t_i), c in rt_deg.items():
        rel_in_degs[r_i].append(c)

    v_card_h = np.zeros((R, E), dtype=np.float32)
    v_card_t = np.zeros((R, E), dtype=np.float32)

    for r in range(R):
        od = rel_out_degs[r]
        idg = rel_in_degs[r]
        n_edges = sum(od)
        if n_edges > 0:
            func_score[r] = len(od) / float(n_edges)
            inv_func_score[r] = len(idg) / float(n_edges)
            max_out_card[r] = float(max(1.0, np.percentile(od, 95)))
            max_in_card[r] = float(max(1.0, np.percentile(idg, 95)))

    # Strict functional / inverse-functional sh:maxCount shapes (phi >= func_threshold)
    for (h_i, r_i), c in hr_deg.items():
        if func_score[r_i] >= func_threshold and c >= max_out_card[r_i]:
            v_card_h[r_i, h_i] = float(func_score[r_i])

    for (r_i, t_i), c in rt_deg.items():
        if inv_func_score[r_i] >= func_threshold and c >= max_in_card[r_i]:
            v_card_t[r_i, t_i] = float(inv_func_score[r_i])

    # 4. Empirical sh:not / owl:disjointWith class disjointness (v_disj)
    v_disj_h = np.zeros((R, E), dtype=np.float32)
    v_disj_t = np.zeros((R, E), dtype=np.float32)
    disjoint_pairs: List[Tuple[int, int]] = []

    if C > 1:
        # Consider classes with sufficient support
        supp_cls = [ci for ci in range(C) if cls_counts[ci] >= disjoint_min_support]
        cls_sets = {ci: set(cls_ents[ci]) for ci in supp_cls}
        disj_map: Dict[int, Set[int]] = defaultdict(set)

        for i_idx in range(len(supp_cls)):
            c1 = supp_cls[i_idx]
            s1 = cls_sets[c1]
            for j_idx in range(i_idx + 1, len(supp_cls)):
                c2 = supp_cls[j_idx]
                s2 = cls_sets[c2]
                inter = len(s1 & s2)
                jacc = inter / float(len(s1) + len(s2) - inter)
                # Also ensure expected overlap under independence would be >= 2.0
                expected = (len(s1) * len(s2)) / float(n_typed)
                if jacc <= disjoint_max_jaccard and expected >= 2.0:
                    disj_map[c1].add(c2)
                    disj_map[c2].add(c1)
                    disjoint_pairs.append((cid_list[c1], cid_list[c2]))

        for r in range(R):
            # Gate empirical disjointness strictly to explicitly declared target classes
            # (prevents false disjointness on polymorphic unsigned relations under heavy masking).
            for is_tail, raw_cls_map, target_arr in (
                (False, ds.rel_dom, v_disj_h),
                (True, ds.rel_ran, v_disj_t),
            ):
                t_cids = [cid2idx[c] for c in raw_cls_map.get(r, set()) if c in cid2idx]
                if not t_cids:
                    continue
                # Classes disjoint with ALL declared target classes of (r, pos)
                common_disj: Optional[Set[int]] = None
                for tc in t_cids:
                    dset = disj_map.get(tc, set())
                    common_disj = set(dset) if common_disj is None else (common_disj & dset)
                if not common_disj:
                    continue
                row = np.zeros(E, dtype=np.float32)
                for dc in common_disj:
                    if cls_ents[dc]:
                        row[cls_ents[dc]] = 1.0
                # Never penalize an entity that actually holds one of the target classes
                for tc in t_cids:
                    if cls_ents[tc]:
                        row[cls_ents[tc]] = 0.0
                target_arr[r] = row

    # Pack into float16 to halve host/GPU memory footprint for 100k-entity KGs (v_m in [0, 1])
    v_head = np.empty((R, E, 5), dtype=np.float16)
    v_head[:, :, 0] = v_exp_h; del v_exp_h
    v_head[:, :, 1] = v_soft_h; del v_soft_h
    v_head[:, :, 2] = v_sig_h; del v_sig_h
    v_head[:, :, 3] = v_card_h; del v_card_h
    v_head[:, :, 4] = v_disj_h; del v_disj_h

    v_tail = np.empty((R, E, 5), dtype=np.float16)
    v_tail[:, :, 0] = v_exp_t; del v_exp_t
    v_tail[:, :, 1] = v_soft_t; del v_soft_t
    v_tail[:, :, 2] = v_sig_t; del v_sig_t
    v_tail[:, :, 3] = v_card_t; del v_card_t
    v_tail[:, :, 4] = v_disj_t; del v_disj_t

    stats = {
        "num_classes": float(C),
        "typed_entity_ratio": float(has_type.mean()),
        "explicit_dom_ratio": float(sum(1 for r in range(R) if ds.rel_dom.get(r)) / max(1, R)),
        "explicit_ran_ratio": float(sum(1 for r in range(R) if ds.rel_ran.get(r)) / max(1, R)),
        "functional_rels": float((func_score >= func_threshold).sum()),
        "inv_functional_rels": float((inv_func_score >= func_threshold).sum()),
        "mined_disjoint_pairs": float(len(disjoint_pairs)),
    }

    return SHACLViolationStore(
        v_head=v_head,
        v_tail=v_tail,
        func_score=func_score,
        inv_func_score=inv_func_score,
        max_out_card=max_out_card,
        max_in_card=max_in_card,
        disjoint_pairs=disjoint_pairs,
        soft_dom_top=soft_dom_top,
        soft_ran_top=soft_ran_top,
        stats=stats,
    )


def compile_shacl_shapes_graph(
    ds: SchemaKGDataset,
    store: SHACLViolationStore,
    output_ttl_path: Optional[str] = None,
    max_relations: Optional[int] = None,
) -> Graph:
    """Serialize extracted constraints into a W3C-compliant SHACL Shapes Graph (Turtle)."""
    SH = Namespace("http://www.w3.org/ns/shacl#")
    KG = Namespace("http://example.org/kg/")
    EXS = Namespace("http://example.org/shapes/")

    g = Graph()
    g.bind("sh", SH)
    g.bind("kg", KG)
    g.bind("exs", EXS)
    g.bind("rdf", RDF)
    g.bind("rdfs", RDFS)

    id2rel = {v: k for k, v in ds.rel2id.items()}
    id2cls = {v: k for k, v in ds.class2id.items()}

    def safe_local(name: str, prefix: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(name))
        return f"{prefix}_{cleaned[:80]}"

    n_rels = ds.num_relations if max_relations is None else min(ds.num_relations, max_relations)

    for r in range(n_rels):
        r_uri = KG[safe_local(id2rel.get(r, f"r{r}"), f"rel{r}")]
        shape_uri = EXS[f"RelShape_{r}"]
        g.add((shape_uri, RDF.type, SH.NodeShape))
        g.add((shape_uri, SH.targetSubjectsOf, r_uri))

        # Domain sh:class constraint
        dom_cids = list(ds.rel_dom.get(r, set()))
        if dom_cids:
            if len(dom_cids) == 1:
                c_uri = KG[safe_local(id2cls.get(dom_cids[0], f"c{dom_cids[0]}"), f"cls{dom_cids[0]}")]
                g.add((shape_uri, SH["class"], c_uri))
            else:
                # sh:or over domain classes
                b_list = BNode()
                g.add((shape_uri, SH["or"], b_list))
                cur = b_list
                for idx, cid in enumerate(dom_cids):
                    item = BNode()
                    c_uri = KG[safe_local(id2cls.get(cid, f"c{cid}"), f"cls{cid}")]
                    g.add((item, SH["class"], c_uri))
                    g.add((cur, RDF.first, item))
                    if idx + 1 < len(dom_cids):
                        nxt = BNode()
                        g.add((cur, RDF.rest, nxt))
                        cur = nxt
                    else:
                        g.add((cur, RDF.rest, RDF.nil))

        # PropertyShape for range & maxCount cardinality
        ran_cids = list(ds.rel_ran.get(r, set()))
        has_card = store.func_score[r] >= 0.65
        if ran_cids or has_card:
            ps = BNode()
            g.add((shape_uri, SH.property, ps))
            g.add((ps, SH.path, r_uri))
            if len(ran_cids) == 1:
                c_uri = KG[safe_local(id2cls.get(ran_cids[0], f"c{ran_cids[0]}"), f"cls{ran_cids[0]}")]
                g.add((ps, SH["class"], c_uri))
            if has_card:
                g.add((ps, SH.maxCount, Literal(int(round(store.max_out_card[r])), datatype=XSD.integer)))
                g.add((ps, SH.severity, SH.Warning))

    if output_ttl_path is not None:
        g.serialize(destination=output_ttl_path, format="turtle")
    return g


def validate_predictions_with_pyshacl(
    ds: SchemaKGDataset,
    shapes_graph: Graph,
    predicted_triples: List[Tuple[int, int, int]],
    use_eval_types: bool = True,
) -> Dict[str, float]:
    """Independently verify predicted triples against a W3C SHACL Shapes Graph using pyshacl."""
    KG = Namespace("http://example.org/kg/")
    id2rel = {v: k for k, v in ds.rel2id.items()}
    id2cls = {v: k for k, v in ds.class2id.items()}
    et_map = ds.eval_ent_types if use_eval_types else ds.ent_types

    def safe_local(name: str, prefix: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(name))
        return f"{prefix}_{cleaned[:80]}"

    data_g = Graph()
    data_g.bind("kg", KG)
    seen_ents: Set[int] = set()

    for h, r, t in predicted_triples:
        h_uri = KG[f"ent_{h}"]
        t_uri = KG[f"ent_{t}"]
        r_uri = KG[safe_local(id2rel.get(r, f"r{r}"), f"rel{r}")]
        data_g.add((h_uri, r_uri, t_uri))
        for e, e_uri in ((h, h_uri), (t, t_uri)):
            if e not in seen_ents:
                seen_ents.add(e)
                for cid in et_map.get(e, set()):
                    c_uri = KG[safe_local(id2cls.get(cid, f"c{cid}"), f"cls{cid}")]
                    data_g.add((e_uri, RDF.type, c_uri))

    conforms, results_graph, _ = pyshacl.validate(
        data_graph=data_g,
        shacl_graph=shapes_graph,
        inference="none",
        abort_on_first=False,
        allow_infos=True,
        allow_warnings=True,
    )
    SH = Namespace("http://www.w3.org/ns/shacl#")
    violations = 0
    warnings = 0
    for res in results_graph.subjects(RDF.type, SH.ValidationResult):
        sev = results_graph.value(res, SH.resultSeverity)
        if sev == SH.Warning:
            warnings += 1
        else:
            violations += 1

    n_triples = max(1, len(predicted_triples))
    return {
        "conforms_all": float(conforms),
        "violations": float(violations),
        "warnings": float(warnings),
        "violation_rate": float(violations) / n_triples,
        "conformance_rate": max(0.0, 1.0 - float(violations) / n_triples),
    }
