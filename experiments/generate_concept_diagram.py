"""Generate high-level conceptual architecture diagram for WireNet (outputs/wirenet_concept.png)."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def draw_circle_node(ax, x, y, r, label, facecolor, edgecolor, lw=2.0, fontsize=9, sublabel=None):
    circ = patches.Circle((x, y), r, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=4)
    ax.add_patch(circ)
    ax.text(x, y + (0.015 if sublabel else 0.0), label, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color="#1a1a1a", zorder=5)
    if sublabel:
        ax.text(x, y - 0.05, sublabel, ha="center", va="center",
                fontsize=7.2, color="#444444", zorder=5)


def draw_curved_arrow(ax, p1, p2, rad=0.0, color="#1971c2", lw=1.8, ls="-", alpha=0.9):
    arrow = patches.FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=3,
    )
    ax.add_patch(arrow)


def generate_diagram():
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel 1: Sparse Cross-Layer DAG (WireDAG)
    # =========================================================================
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("1. Sparse Cross-Layer DAG (WireDAG)", fontsize=11.5, fontweight="bold", pad=10, color="#1864ab")

    # Nodes in topological order
    pos = {
        "in": (0.10, 0.50),
        "n0": (0.31, 0.72),
        "n1": (0.36, 0.28),
        "n2": (0.62, 0.68),
        "n3": (0.64, 0.26),
        "out": (0.89, 0.50),
    }

    # Pruned (dead) wires z=0
    draw_curved_arrow(ax, (0.15, 0.52), (0.56, 0.68), rad=0.18, color="#ced4da", lw=1.1, ls="--", alpha=0.8)
    draw_curved_arrow(ax, (0.37, 0.70), (0.58, 0.29), rad=-0.05, color="#ced4da", lw=1.1, ls="--", alpha=0.8)
    draw_curved_arrow(ax, (0.42, 0.29), (0.83, 0.47), rad=-0.12, color="#ced4da", lw=1.1, ls="--", alpha=0.8)

    # Active wires (solid blue/orange for skip vs deep)
    draw_curved_arrow(ax, (0.15, 0.54), (0.25, 0.69), rad=0.05, color="#1971c2", lw=2.2)
    draw_curved_arrow(ax, (0.15, 0.46), (0.30, 0.30), rad=-0.05, color="#1971c2", lw=2.2)
    # Direct 0-hop/1-hop skip from n0 to out (arc cleanly above N2)
    draw_curved_arrow(ax, (0.35, 0.78), (0.85, 0.56), rad=-0.42, color="#2b8a3e", lw=2.3)
    # Deep cross-node chain
    draw_curved_arrow(ax, (0.37, 0.70), (0.56, 0.68), rad=0.0, color="#1971c2", lw=2.0)
    draw_curved_arrow(ax, (0.42, 0.31), (0.57, 0.64), rad=0.05, color="#1971c2", lw=2.0)
    draw_curved_arrow(ax, (0.42, 0.27), (0.58, 0.26), rad=0.0, color="#1971c2", lw=2.0)
    draw_curved_arrow(ax, (0.66, 0.62), (0.65, 0.33), rad=-0.12, color="#1971c2", lw=2.0)
    draw_curved_arrow(ax, (0.68, 0.66), (0.84, 0.53), rad=-0.05, color="#1971c2", lw=2.2)
    draw_curved_arrow(ax, (0.70, 0.29), (0.84, 0.46), rad=0.08, color="#1971c2", lw=2.2)

    draw_circle_node(ax, *pos["in"], 0.065, "x", "#e7f5ff", "#1971c2")
    draw_circle_node(ax, *pos["n0"], 0.072, "N0", "#d3f9d8", "#2b8a3e", sublabel="d=0")
    draw_circle_node(ax, *pos["n1"], 0.072, "N1", "#fff4e6", "#d9480f", lw=2.6, sublabel="d=1*")
    draw_circle_node(ax, *pos["n2"], 0.072, "N2", "#e7f5ff", "#1971c2", sublabel="d=0")
    draw_circle_node(ax, *pos["n3"], 0.072, "N3", "#fff4e6", "#d9480f", lw=2.6, sublabel="d=2*")
    draw_circle_node(ax, *pos["out"], 0.065, "y", "#f3f0ff", "#6741d9")

    # Legend box inside Panel 1
    ax.text(0.55, 0.92, "Short skip wire (easy features)", ha="center", fontsize=8.2,
            color="#2b8a3e", fontweight="bold")
    ax.text(0.50, 0.07,
            "Wire strength:  α(x) = z_ij (L0 topology) · r_ij(x) (dynamic gate)\n"
            "Dashed gray = pruned wires (z = 0)  |  Orange = subdivided nodes",
            ha="center", va="center", fontsize=7.8, color="#495057",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#dee2e6"))

    # =========================================================================
    # Panel 2: Non-Destructive Fractal Subdivision
    # =========================================================================
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("2. Non-Destructive Fractal Subdivision", fontsize=11.5, fontweight="bold", pad=10, color="#c92a2a")

    # Outer container box representing a subdivided FractalNode
    outer = patches.FancyBboxPatch((0.10, 0.17), 0.80, 0.72, boxstyle="round,pad=0.03,rounding_size=0.05",
                                   facecolor="#fff9db", edgecolor="#d9480f", linewidth=2.2, linestyle="--", zorder=1)
    ax.add_patch(outer)
    ax.text(0.50, 0.85, "Inside Subdivided Node v  (depth d -> d+1)", ha="center",
            fontsize=8.8, fontweight="bold", color="#d9480f", zorder=5)

    # Input & Sum output cleanly outside outer box
    ax.text(0.03, 0.54, "a_v", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1a1a1a")
    ax.text(0.97, 0.54, "h_v", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1a1a1a")

    # Top path: Coarse Leaf (preserved intact)
    coarse_box = patches.FancyBboxPatch((0.25, 0.64), 0.42, 0.14, boxstyle="round,pad=0.02",
                                        facecolor="#d3f9d8", edgecolor="#2b8a3e", linewidth=2.0, zorder=4)
    ax.add_patch(coarse_box)
    ax.text(0.46, 0.71, "Coarse Micro-MLP  f_coarse(a_v)\n(Always preserved intact)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1b4332", zorder=5)

    # Bottom path: Zoom Gate -> Child WireDAG
    gate_box = patches.FancyBboxPatch((0.17, 0.30), 0.21, 0.18, boxstyle="round,pad=0.02",
                                      facecolor="#e7f5ff", edgecolor="#1971c2", linewidth=1.8, zorder=4)
    ax.add_patch(gate_box)
    ax.text(0.275, 0.39, "Zoom Gate\ng_v(x) in [0,1]", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1864ab", zorder=5)

    sub_box = patches.FancyBboxPatch((0.46, 0.25), 0.30, 0.28, boxstyle="round,pad=0.02",
                                     facecolor="#ffe3e3", edgecolor="#c92a2a", linewidth=2.0, zorder=4)
    ax.add_patch(sub_box)
    ax.text(0.61, 0.47, "Child WireDAG", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#a61e4d", zorder=5)
    # Mini child nodes inside sub_box
    draw_circle_node(ax, 0.525, 0.35, 0.032, "c0", "#ffffff", "#c92a2a", lw=1.3, fontsize=7)
    draw_circle_node(ax, 0.615, 0.38, 0.032, "c1", "#ffffff", "#c92a2a", lw=1.3, fontsize=7)
    draw_circle_node(ax, 0.695, 0.33, 0.032, "c2*", "#fff4e6", "#d9480f", lw=1.6, fontsize=6.8)
    draw_curved_arrow(ax, (0.555, 0.36), (0.585, 0.37), color="#c92a2a", lw=1.1)
    draw_curved_arrow(ax, (0.645, 0.37), (0.665, 0.34), color="#c92a2a", lw=1.1)
    ax.text(0.61, 0.275, "(can subdivide again -> d=2,3...)", ha="center", va="center",
            fontsize=6.6, color="#862e9c", zorder=5)

    # Sum circle
    draw_circle_node(ax, 0.84, 0.54, 0.045, "+", "#f3f0ff", "#6741d9", lw=2.0, fontsize=13)

    # Arrows inside Panel 2
    draw_curved_arrow(ax, (0.06, 0.54), (0.23, 0.71), rad=0.12, color="#2b8a3e", lw=2.0)
    draw_curved_arrow(ax, (0.06, 0.54), (0.15, 0.39), rad=-0.12, color="#1971c2", lw=2.0)
    draw_curved_arrow(ax, (0.39, 0.39), (0.445, 0.39), color="#c92a2a", lw=2.0)
    draw_curved_arrow(ax, (0.69, 0.71), (0.80, 0.57), rad=-0.12, color="#2b8a3e", lw=2.0)
    draw_curved_arrow(ax, (0.77, 0.39), (0.81, 0.50), rad=0.12, color="#c92a2a", lw=2.0)
    draw_curved_arrow(ax, (0.89, 0.54), (0.945, 0.54), color="#6741d9", lw=2.2)

    ax.text(0.50, 0.07,
            "y_v(x) = f_coarse(x) + g_v(x) · SubDAG_v(x)   (zero-init -> 0 loss jump)\n"
            "Easy inputs: g_v(x) = 0 (skip SubDAG)  |  Hard inputs: zoom deeper",
            ha="center", va="center", fontsize=7.8, color="#495057",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#dee2e6"))

    # =========================================================================
    # Panel 3: Adaptive Mesh Refinement Intuition
    # =========================================================================
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("3. Target Intuition: Neural Adaptive Mesh", fontsize=11.5, fontweight="bold", pad=10, color="#2b8a3e")

    # Draw a 4x4 coarse grid with recursive refinement in top-right cell
    gx0, gy0, size = 0.14, 0.19, 0.66
    rect = patches.Rectangle((gx0, gy0), size, size, facecolor="#f1f8f5", edgecolor="#2b8a3e", lw=2.0)
    ax.add_patch(rect)

    # Coarse 4x4 grid lines (d=0)
    step = size / 4
    for i in range(1, 4):
        ax.plot([gx0 + i * step, gx0 + i * step], [gy0, gy0 + size], color="#8ce99a", lw=1.2)
        ax.plot([gx0, gx0 + size], [gy0 + i * step, gy0 + i * step], color="#8ce99a", lw=1.2)

    # Highlight d=1 refined 2x2 patch around cell (2,2)
    rx1, ry1, rs1 = gx0 + 2 * step, gy0 + 2 * step, step
    ax.add_patch(patches.Rectangle((rx1, ry1), rs1, rs1, facecolor="#fff4e6", edgecolor="#d9480f", lw=2.0, zorder=3))
    ax.plot([rx1 + rs1 / 2, rx1 + rs1 / 2], [ry1, ry1 + rs1], color="#fd7e14", lw=1.3, zorder=4)
    ax.plot([rx1, rx1 + rs1], [ry1 + rs1 / 2, ry1 + rs1 / 2], color="#fd7e14", lw=1.3, zorder=4)

    # Highlight d=2 nested refined patch inside top-right sub-cell
    rx2, ry2, rs2 = rx1 + rs1 / 2, ry1 + rs1 / 2, rs1 / 2
    ax.add_patch(patches.Rectangle((rx2, ry2), rs2, rs2, facecolor="#ffe3e3", edgecolor="#c92a2a", lw=2.0, zorder=5))
    ax.plot([rx2 + rs2 / 2, rx2 + rs2 / 2], [ry2, ry2 + rs2], color="#e03131", lw=1.1, zorder=6)
    ax.plot([rx2, rx2 + rs2], [ry2 + rs2 / 2, ry2 + rs2 / 2], color="#e03131", lw=1.1, zorder=6)

    # Labels pointing to regions
    ax.text(gx0 + 0.165, gy0 + 0.16, "Smooth domain\nDepth d=0 only\n(g = 0, fast)", ha="center", va="center",
            fontsize=8.0, color="#2b8a3e", fontweight="bold", zorder=7)
    ax.annotate("Level-1 detail\n(d=1 zoom)", xy=(rx1 + rs1 * 0.25, ry1 + rs1 * 0.25),
                xytext=(0.17, 0.73), fontsize=7.8, fontweight="bold", color="#d9480f",
                arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.5), zorder=8)
    ax.annotate("Nested sharp singularity (d=2)", xy=(rx2 + rs2 * 0.5, ry2 + rs2 * 0.5),
                xytext=(0.64, 0.92), ha="center", fontsize=7.8, fontweight="bold", color="#c92a2a",
                arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=1.5), zorder=8)

    ax.text(0.50, 0.07,
            "Goal: spend deep compute ONLY where residual complexity\n"
            "or task conflict demands it—not uniformly everywhere",
            ha="center", va="center", fontsize=7.8, color="#495057",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#dee2e6"))

    plt.tight_layout(w_pad=1.5)
    out = Path("outputs/wirenet_concept.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved concept diagram -> {out}")


if __name__ == "__main__":
    generate_diagram()
