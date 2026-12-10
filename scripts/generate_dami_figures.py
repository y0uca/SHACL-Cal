"""Regenerate all 6 publication-grade, visually spotless DAMI vector PDF figures
incorporating all P0/P1 revision results (multi-KG stress test, 5-seed 95% CI error bars,
continuous Pareto frontier sweep, shared-legend selective prediction, 4-panel sensitivity)
and print exact P1 table numbers for manuscript editing.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
DAMI_DIR = os.path.join(ROOT, "paper_dami")
os.makedirs(DAMI_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.8,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_VAN = "#7F8C8D"
C_PLT = "#E69F00"
C_RPL = "#8E44AD"
C_HRD = "#D55E00"
C_OUR = "#0072B2"
C_SYN = "#009E73"


def main():
    d_main = json.load(open(os.path.join(RES_DIR, "dami_main_6datasets.json")))
    d_sel = json.load(open(os.path.join(RES_DIR, "dami_selective_prediction.json")))
    d_sen = json.load(open(os.path.join(RES_DIR, "dami_sensitivity.json")))
    p4 = json.load(open(os.path.join(RES_DIR, "phase4_stress.json")))
    p5 = json.load(open(os.path.join(RES_DIR, "phase5_pyshacl_cases.json")))
    p1s = json.load(open(os.path.join(RES_DIR, "dami_p1_studies.json")))
    s5 = json.load(open(os.path.join(RES_DIR, "dami_5seed_stability.json")))
    jk5 = json.load(open(os.path.join(RES_DIR, "dami_5seed_jackknife.json")))["stability_jackknife"]

    # Fig 2: 2x3 Multi-KG Schema-Incompleteness Stress Test (FB15k187 + Yago14k)
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.1), dpi=300)
    ent_rates = [0, 25, 50, 75, 90]
    rel_rates = [0, 25, 50, 75, 100]
    models = ["ComplEx", "RotatE"]

    def _avg_p4(bucket, rates, meth, key):
        return np.array([np.mean([bucket[str(r)][m][meth][key] for m in models]) for r in rates])

    for row_i, (ds_lbl, src, mk_mrr, mk_nll, mk_s10) in enumerate([
        ("FB15k187", p4, "mrr_mean", "nll_mean", "sem10_mean"),
        ("Yago14k", p1s["yago_stress"], "mrr", "nll", "sem10"),
    ]):
        for col_i, (kind, rates, mkey, ylabel, sub) in enumerate([
            ("entity_type_drop", ent_rates, mk_mrr, "Filtered MRR (↑)", f"({ 'ad'[row_i] }) {ds_lbl}: Ent-Drop MRR"),
            ("entity_type_drop", ent_rates, mk_nll, "Test NLL (↓)", f"({ 'be'[row_i] }) {ds_lbl}: Ent-Drop NLL"),
            ("rel_sig_drop", rel_rates, mk_s10, "Ground-Truth Sem@10 (↑)", f"({ 'cf'[row_i] }) {ds_lbl}: Rel-Drop Sem@10"),
        ]):
            ax = axes[row_i, col_i]
            ax.plot(rates, _avg_p4(src[kind], rates, "Vanilla", mkey), "--o", color=C_VAN, lw=1.5, ms=4.2, label="Vanilla")
            ax.plot(rates, _avg_p4(src[kind], rates, "HardFilter", mkey), "-s", color=C_HRD, lw=1.7, ms=4.2, label="HardFilter")
            ax.plot(rates, _avg_p4(src[kind], rates, "SHACL-Cal", mkey), "-^", color=C_OUR, lw=2.0, ms=4.8, label="SHACL-Cal (Ours)")
            ax.set_title(sub)
            ax.set_ylabel(ylabel)
            ax.set_xticks(rates)
            if row_i == 1:
                ax.set_xlabel("Masked Entity Types (%)" if col_i < 2 else "Masked Domain/Range (%)")
            ax.grid(True, alpha=0.25, ls=":")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96], pad=0.9)
    fig.savefig(os.path.join(DAMI_DIR, "fig2_stress_test.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Reliability Diagrams + 5-Seed Stability with 95% CI Error Bars
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25), dpi=300)
    for idx, ds_name in enumerate(["FB15k187", "NELL-995+"]):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect")
        bdata = p5["reliability_bins"][ds_name]
        for mname, col, mk, ls in [
            ("Vanilla", C_VAN, "o", ":"),
            ("Platt", C_PLT, "D", "-."),
            ("HardFilter", C_HRD, "s", "--"),
            ("SHACL-Cal", C_OUR, "^", "-"),
        ]:
            xs = [c for c, a in zip(bdata[mname]["confs"], bdata[mname]["accs"]) if c is not None]
            ys = [a for c, a in zip(bdata[mname]["confs"], bdata[mname]["accs"]) if c is not None]
            ax.plot(xs, ys, marker=mk, ls=ls, color=col, lw=1.8 if mname == "SHACL-Cal" else 1.25, ms=3.8, label=mname)
        ax.set_title(f"({'ab'[idx]}) Reliability: {ds_name}")
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.04)
        ax.grid(True, alpha=0.25, ls=":")
        if idx == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", loc="lower right", fontsize=7.0)

    # Panel (c): 5-seed RBO@10 with Leave-One-Seed-Out Jackknife 95% CI (df=4, U-statistic)
    ax = axes[2]
    backbones = ["TransE", "DistMult", "ComplEx", "RotatE"]
    s5_ds = ["Yago14k", "FB15k187", "NELL-995+", "NELL-995+_10_30_10"]
    x = np.arange(len(backbones))
    w = 0.25
    for off, mname, col in [(-w, "Vanilla", C_VAN), (0.0, "HardFilter", C_HRD), (w, "SHACL-Cal", C_OUR)]:
        means = [np.mean([jk5[d][b][mname]["rbo10"]["mean"] for d in s5_ds]) for b in backbones]
        # Conservative average of leave-one-seed-out Jackknife 95% CIs (df=4) across the 4 benchmarks
        cis = [float(np.mean([jk5[d][b][mname]["rbo10"]["ci95_jack"] for d in s5_ds])) for b in backbones]
        ax.bar(x + off, means, width=w, yerr=cis, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#222222"}, color=col, label=mname)
    ax.set_title("(c) 5-Seed RBO@10 (Jackknife 95% CI)")
    ax.set_xticks(x); ax.set_xticklabels(backbones)
    ax.set_ylabel("Cross-Seed RBO@10 (↑)")
    ax.set_ylim(0, 0.74)
    ax.grid(True, axis="y", alpha=0.25, ls=":")
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=6.9, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(pad=0.9)
    fig.savefig(os.path.join(DAMI_DIR, "fig3_reliability_stability.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Learned multipliers and continuous Pareto sweeps
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.15), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    ax = axes[0]
    ds_order = ["FB15k187", "Yago14k", "DBpedia77k", "NELL-995+", "NELL-995+_10_30_10", "DB100k+"]
    ds_labels = ["FB15k187", "Yago14k", "DBpedia77k", "NELL-995+", "NELL-Mask", "DB100k+"]
    c_keys = ["v_explicit", "v_soft_type", "v_sig", "v_card", "v_disj"]
    c_labels = [r"$v_{\mathrm{exp}}$", r"$v_{\mathrm{soft}}$", r"$v_{\mathrm{sig}}$", r"$v_{\mathrm{card}}$", r"$v_{\mathrm{disj}}$"]
    mat = np.zeros((len(ds_order), len(c_keys)))
    for i, d in enumerate(ds_order):
        for j, k in enumerate(c_keys):
            mat[i, j] = np.mean([d_main[d]["models"][b]["SHACL-Cal"]["lambdas_mean"][k] for b in backbones])
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(c_keys))); ax.set_xticklabels(c_labels)
    ax.set_yticks(range(len(ds_order))); ax.set_yticklabels(ds_labels)
    ax.set_title("(a) Learned Multipliers ($\\lambda_m$)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color="white" if val > mat.max() * 0.55 else "black", fontsize=7.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"$\lambda_m$", fontsize=8)

    for idx, (dk, title) in enumerate([("NELL-995+_10_30_10", "(b) Pareto Sweep: NELL-Mask"), ("DB100k+", "(c) Pareto Sweep: DB100k+")]):
        ax = axes[idx + 1]
        hc = p1s["pareto_sweep"][dk]["hard_curve"]
        sc = p1s["pareto_sweep"][dk]["shacl_curve"]
        ax.plot([x["sem10"] for x in hc], [x["mrr"] for x in hc], "--s", color=C_HRD, lw=1.6, ms=4.3, label=r"Soft-HardFilter ($\tau$)")
        ax.plot([x["sem10"] for x in sc], [x["mrr"] for x in sc], "-^", color=C_OUR, lw=2.0, ms=5.0, label=r"SHACL-Cal ($s\cdot\boldsymbol{\lambda}$)")
        # Highlight default s=1.0 point
        def_pt = [x for x in sc if abs(x["param"] - 1.0) < 1e-6][0]
        ax.scatter([def_pt["sem10"]], [def_pt["mrr"]], s=110, marker="*", color=C_SYN, edgecolors="black", lw=0.6, zorder=6, label="Default ($s=1$)")
        ax.set_title(title)
        ax.set_xlabel("Ground-Truth Sem@10 (↑)")
        ax.set_ylabel("Filtered MRR (↑)")
        ax.grid(True, alpha=0.25, ls=":")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                  loc="lower right" if idx == 0 else "lower left", fontsize=7.0)

    fig.tight_layout(pad=0.9)
    fig.savefig(os.path.join(DAMI_DIR, "fig4_lambdas_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Selective prediction risk-coverage curves
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.95), dpi=300)
    sel_ds = [("FB15k187", "FB15k187"), ("NELL-995+", "NELL-995+"),
              ("NELL-995+_10_30_10", "NELL-Mask"), ("DB100k+", "DB100k+")]
    for idx, (dk, title) in enumerate(sel_ds):
        ax = axes[idx]
        for m, col, ls, mk in [
            ("Vanilla", C_VAN, ":", "o"),
            ("Rel-Platt", C_RPL, "-.", "D"),
            ("HardFilter", C_HRD, "--", "s"),
            ("SHACL-Cal", C_OUR, "-", "^"),
        ]:
            cov = d_sel[dk]["ComplEx"][m]["coverages"]
            risk = np.mean([d_sel[dk][b][m]["risks"] for b in ["ComplEx", "RotatE"]], axis=0)
            ax.plot(cov, risk, ls=ls, color=col, marker=mk, markevery=3, ms=3.8,
                    lw=2.0 if m == "SHACL-Cal" else 1.35, label=m)
        aurc_ours = np.mean([d_sel[dk][b]["SHACL-Cal"]["aurc"] for b in ["ComplEx", "RotatE"]])
        aurc_hard = np.mean([d_sel[dk][b]["HardFilter"]["aurc"] for b in ["ComplEx", "RotatE"]])
        ax.set_title(f"({'abcd'[idx]}) {title}\nAURC: {aurc_ours:.3f} vs {aurc_hard:.3f}", fontsize=8.3)
        ax.set_xlabel("Coverage")
        if idx == 0:
            ax.set_ylabel("Selective Risk (1 - Prec.)")
        ax.set_xlim(0.1, 1.0)
        ax.grid(True, alpha=0.25, ls=":")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8.2)
    fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.7)
    fig.savefig(os.path.join(DAMI_DIR, "fig5_selective_prediction.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Fig 6: 4-Panel Hyperparameter Sensitivity (eta_owa, gamma_rank, kappa_lift, kappa_pmi)
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.75), dpi=300)
    specs = [
        (d_sen["eta_owa"], r"$\eta_{\mathrm{owa}}$", r"(a) $\eta_{\mathrm{owa}}$"),
        (d_sen["gamma_rank"], r"$\gamma_{\mathrm{rank}}$", r"(b) $\gamma_{\mathrm{rank}}$"),
        (p1s["kappa_sensitivity"]["kappa_lift"], r"$\kappa_{\mathrm{lift}}$", r"(c) $\kappa_{\mathrm{lift}}$"),
        (p1s["kappa_sensitivity"]["kappa_pmi"], r"$\kappa_{\mathrm{pmi}}$", r"(d) $\kappa_{\mathrm{pmi}}$"),
    ]
    for idx, (src, xlab, title) in enumerate(specs):
        ax = axes[idx]
        xs = [float(k) for k in src.keys()]
        mrr = [np.mean([src[str(x)][b]["mrr"] for b in models]) for x in xs]
        sem = [np.mean([src[str(x)][b]["sem10"] for b in models]) for x in xs]
        ece = [np.mean([src[str(x)][b]["ece"] for b in models]) for x in xs]
        l1, = ax.plot(xs, mrr, "-o", color=C_OUR, lw=1.7, ms=4.0, label="MRR (↑)")
        l2, = ax.plot(xs, sem, "-s", color=C_SYN, lw=1.7, ms=4.0, label="Sem@10 (↑)")
        ax.set_ylim(0.25, 0.95)
        ax2 = ax.twinx()
        l3, = ax2.plot(xs, ece, "--^", color=C_HRD, lw=1.5, ms=4.0, label="ECE (↓)")
        ax2.set_ylim(0.0, 0.16)
        ax2.tick_params(axis="y", labelcolor=C_HRD)
        if idx == 3:
            ax2.set_ylabel("ECE (↓)", color=C_HRD)
        else:
            ax2.tick_params(axis="y", right=False, labelright=False)
            ax2.spines["right"].set_visible(False)
        ax.set_xlabel(xlab)
        if idx == 0:
            ax.set_ylabel("MRR / Sem@10 (↑)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25, ls=":")

    fig.legend([l1, l2, l3], ["MRR (↑)", "Sem@10 (↑)", "ECE (↓)"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8.3)
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=0.7)
    fig.savefig(os.path.join(DAMI_DIR, "fig6_sensitivity.pdf"), bbox_inches="tight")
    plt.close(fig)

    print("Saved all 5 updated data figures (Fig 2-6) to paper_dami/!")

    # Print exact P1 table numbers for manuscript writing
    print("\n=== TABLE: 4-STAGE NORMALIZATION + STAT-RULE (avg ComplEx & RotatE) ===")
    for ds_name in ["FB15k187", "NELL-995+", "NELL-995+_10_30_10", "DB100k+"]:
        print(f"  [{ds_name}]")
        for m in ["Platt", "RawRel-Z", "Rel-Platt", "Stat-Rule", "HardFilter", "SHACL-Cal"]:
            vals = [p1s["norm_and_statrule"][ds_name][b][m] for b in models]
            print(f"    {m:10s} | MRR={np.mean([x['mrr'] for x in vals]):.4f} | Sem10={np.mean([x['sem10'] for x in vals]):.4f} | "
                  f"ECE={np.mean([x['ece'] for x in vals]):.4f} | NLL={np.mean([x['nll'] for x in vals]):.4f} | AUC={np.mean([x['auroc'] for x in vals]):.4f}")

    print("\n=== TABLE: 5-SEED STABILITY SUMMARY (mean +/- 95% CI across 10 pairs) ===")
    for ds_name in s5_ds:
        print(f"  [{ds_name}]")
        for b in backbones:
            sv = s5[ds_name][b]["Vanilla"]["stability_5seed"]
            sh = s5[ds_name][b]["HardFilter"]["stability_5seed"]
            ss = s5[ds_name][b]["SHACL-Cal"]["stability_5seed"]
            ms = s5[ds_name][b]["SHACL-Cal"]
            mv = s5[ds_name][b]["Vanilla"]
            print(f"    {b:8s} | MRR: {mv['mrr_mean']:.4f}±{mv['mrr_std']:.4f} -> {ms['mrr_mean']:.4f}±{ms['mrr_std']:.4f} | "
                  f"RBO@10: Van={sv['rbo10_mean']:.4f}±{sv['rbo10_ci95']:.4f}, Hard={sh['rbo10_mean']:.4f}±{sh['rbo10_ci95']:.4f}, SHACL={ss['rbo10_mean']:.4f}±{ss['rbo10_ci95']:.4f} | "
                  f"J@10: Van={sv['j10_mean']:.4f}±{sv['j10_ci95']:.4f}, SHACL={ss['j10_mean']:.4f}±{ss['j10_ci95']:.4f}")


if __name__ == "__main__":
    main()
