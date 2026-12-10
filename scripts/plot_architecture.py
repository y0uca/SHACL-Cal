"""Generate Figure 1: SHACL-Cal System Architecture Schematic (Vector PDF, visually verified)."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAMI_DIR = os.path.join(ROOT, "paper_dami")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(DAMI_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top",
            fontsize=8.6, fontweight="bold", color=title_color, zorder=3)
    ax.text(x + w / 2, y + h * 0.41, body, ha="center", va="center",
            fontsize=7.3, color="#222222", linespacing=1.28, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, label="", label_dy=0.022):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color="#2C3E50", linewidth=1.3, mutation_scale=1.0, zorder=4,
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + label_dy, label,
                ha="center", va="bottom", fontsize=7.2, style="italic", color="#222222", zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(10.2, 3.35), dpi=300)
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.01, 0.64)
    ax.axis("off")

    # Column 1: Inputs
    draw_box(
        ax, 0.01, 0.30, 0.185, 0.23,
        "1. Pretrained KGEM",
        "Frozen backbone\n(TransE, DistMult,\nComplEx, RotatE)\nZero retraining!\nRaw score $s_\\theta(h,r,t)$",
        fc="#F4F6F7", ec="#566573",
    )
    draw_box(
        ax, 0.01, 0.02, 0.185, 0.23,
        "2. KG & Schema $\\mathcal{S}$",
        "Training graph $\\mathcal{T}_{\\mathrm{train}}$\nRDFS classes, dom/ran\n(Complete, partial,\nmasked, or noisy)",
        fc="#FEF9E7", ec="#B7950B",
    )

    # Column 2: SHACL Shapes Compiler
    draw_box(
        ax, 0.245, 0.02, 0.255, 0.51,
        "3. SHACL Shapes Compiler",
        "Compiles W3C SHACL (.ttl / pyshacl)\n& 5 one-sided energies $\\mathbf{v} \\in [0,1]^5$:\n\n"
        "• $v_{\\mathrm{exp}}$: OWA explicit sh:class\n"
        "• $v_{\\mathrm{soft}}$: Empirical-Bayes soft class\n"
        "• $v_{\\mathrm{sig}}$: Cross-rel sh:PropertyShape\n"
        "• $v_{\\mathrm{card}}$: Functional sh:maxCount\n"
        "• $v_{\\mathrm{disj}}$: Explicit-gated sh:not\n\n"
        "$v_m = 0$ iff conformant (no distortion)",
        fc="#EBF5FB", ec="#2471A3", title_color="#1B4F72",
    )

    # Column 3: Lagrangian Dual Calibration
    draw_box(
        ax, 0.555, 0.02, 0.230, 0.51,
        "4. Lagrangian Dual Cal.",
        "Exponential-tilting optimal posterior\nfitted strictly on $\\mathcal{T}_{\\mathrm{valid}}$ ($\\leq 1.3$s):\n\n"
        "$z_\\phi = \\alpha_r \\tilde{s}_\\theta + \\beta_r - \\boldsymbol{\\lambda}^\\top \\mathbf{v}$\n"
        "$q_\\phi(y=1\\mid h,r,t) = \\sigma(z_\\phi)$\n\n"
        "• Stage 1: Convex BCE + Rank Loss\n"
        "  + Empirical-Bayes rel shrinkage\n"
        "• Stage 2: Order-preserving\n"
        "  temperature rescaling $(T, c)$",
        fc="#E8F8F5", ec="#117864", title_color="#0E6251",
    )

    # Column 4: Unified Outputs
    draw_box(
        ax, 0.835, 0.02, 0.155, 0.51,
        "5. Reliability Gains",
        "Post-hoc pass\n(< 0.5 ms / query):\n\n"
        "1. Accuracy\n   (MRR, Hits@K)\n"
        "2. Sem. Validity\n   (Sem@K, pyshacl)\n"
        "3. Calibration &\n   Selective AURC\n"
        "4. Seed Stability\n   (J@K, RBO@10)",
        fc="#F5EEF8", ec="#7D3C98", title_color="#5B2C6F",
    )

    # Clean orthogonal top routing from Box 1 -> top of Box 4 (ZERO crossing over Box 3!)
    ax.plot([0.1025, 0.1025, 0.670], [0.542, 0.595, 0.595], color="#2C3E50", lw=1.3, zorder=4)
    arr_top = FancyArrowPatch(
        (0.670, 0.595), (0.670, 0.544),
        arrowstyle="-|>,head_length=5,head_width=3",
        color="#2C3E50", linewidth=1.3, mutation_scale=1.0, zorder=4,
    )
    ax.add_patch(arr_top)
    ax.text(0.386, 0.605, "EB-standardized neural score $\\tilde{s}_\\theta(h,r,t)$",
            ha="center", va="bottom", fontsize=7.6, style="italic", color="#222222", zorder=5)

    # Clean horizontal arrows between boxes
    draw_arrow(ax, 0.207, 0.135, 0.233, 0.135)
    draw_arrow(ax, 0.512, 0.275, 0.543, 0.275, "$\\mathbf{v}$", label_dy=0.015)
    draw_arrow(ax, 0.797, 0.275, 0.823, 0.275, "$q_\\phi$", label_dy=0.015)

    for target in [os.path.join(DAMI_DIR, "fig1_architecture.pdf"), os.path.join(FIG_DIR, "fig1_architecture.pdf")]:
        fig.savefig(target, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Regenerated clean fig1_architecture.pdf!")


if __name__ == "__main__":
    main()
