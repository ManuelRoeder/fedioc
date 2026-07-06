"""Publication-quality force-directed graph from REAL captured gradients.

Reads results/capture_seed42_ctu13.npz produced by capture_gradients.py and
renders a 3-panel comparison (FedAvg, FedProx, FedIoC) with convex hulls
around server-discovered clusters, styled to match code/plots.py.

Output: paper/sketches/force_graph_real.{png,pdf}
"""

import argparse
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon as MplPolygon
import networkx as nx
from scipy.spatial import ConvexHull
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = ROOT / "results" / "capture_seed42_ctu13.npz"
OUT = ROOT / "paper" / "sketches"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style — matches code/plots.py
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "text.usetex":        False,
    "font.family":        "serif",
    "font.serif":         ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size":          10,
    "axes.labelsize":     11,
    "axes.titlesize":     11,
    "legend.fontsize":    9,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "axes.linewidth":     0.8,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
})

# Wong-2011 palette for first 8 campaigns; extend with tab20 if needed.
WONG = ["#0072B2", "#E69F00", "#009E73", "#D55E00",
        "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

CLR_OURS = "#3D7EAA"
GRAY = "#666666"
LIGHT_GRAY = "#BFBFBF"

# CTU-13 botnet family names per scenario id (1-13)
CTU13_NAMES = {1: "Neris", 2: "Neris", 3: "Rbot", 4: "Rbot", 5: "Virut",
                6: "Menti", 7: "Sogou", 8: "Murlo", 9: "Neris",
                10: "Rbot", 11: "Rbot", 12: "NSIS", 13: "Virut"}


def _rgba(hex_c, a):
    r, g, b = mcolors.to_rgb(hex_c)
    return (r, g, b, a)


def _palette_for(unique_campaigns):
    """Stable color per campaign id; tab20 fallback for many."""
    if len(unique_campaigns) <= 8:
        return {c: WONG[i] for i, c in enumerate(unique_campaigns)}
    cmap = plt.get_cmap("tab20").colors
    return {c: cmap[i % len(cmap)] for i, c in enumerate(unique_campaigns)}


def _draw_cluster_hulls(ax, pos, cluster_labels, true_labels, palette, pad=0.05):
    n = len(true_labels)
    pts = np.array([pos[i] for i in range(n)])
    for cid in np.unique(cluster_labels):
        members = np.where(cluster_labels == cid)[0]
        if len(members) < 2:
            continue
        camps = true_labels[members]
        unique, counts = np.unique(camps, return_counts=True)
        dominant = unique[np.argmax(counts)]
        purity = counts.max() / len(members)
        hull_color = palette[dominant] if purity == 1.0 else GRAY

        if len(members) == 2:
            p0, p1 = pts[members[0]], pts[members[1]]
            d = p1 - p0
            nv = np.array([-d[1], d[0]])
            nv /= np.linalg.norm(nv) + 1e-9
            r = pad * 2
            verts = [p0 - nv * r - d * 0.1,
                     p0 + nv * r - d * 0.1,
                     p1 + nv * r + d * 0.1,
                     p1 - nv * r + d * 0.1]
        else:
            cluster_pts = pts[members]
            try:
                hull = ConvexHull(cluster_pts)
                verts = cluster_pts[hull.vertices]
                centroid = verts.mean(axis=0)
                verts = centroid + (verts - centroid) * (1 + pad / 0.1)
            except Exception:
                continue
        poly = MplPolygon(verts, closed=True,
                          facecolor=_rgba(hull_color, 0.13),
                          edgecolor=_rgba(hull_color, 0.55),
                          linewidth=1.0, linestyle="--", zorder=0)
        ax.add_patch(poly)


def _draw_panel(ax, S, cluster_labels, true_labels, palette,
                title, peak_ari, emphasis=False):
    n = len(true_labels)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            w = max(0.0, float(S[i, j]))
            if w > 0.05:
                G.add_edge(i, j, weight=w)
    pos = nx.spring_layout(G, weight="weight", k=0.55, seed=42, iterations=400)

    _draw_cluster_hulls(ax, pos, cluster_labels, true_labels, palette)

    for u, v, d in G.edges(data=True):
        w = d["weight"]
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="#444444",
                linewidth=0.3 + 4.5 * w**2,
                alpha=0.10 + 0.55 * w**2,
                zorder=1, solid_capstyle="round")

    node_colors = [palette[true_labels[i]] for i in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=620,
                           edgecolors="black", linewidths=1.3, ax=ax)
    nx.draw_networkx_labels(G, pos,
                            labels={i: f"c{i}" for i in G.nodes()},
                            font_size=9, font_weight="bold",
                            font_color="white", ax=ax)

    ax.set_aspect("equal")
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    p = 0.22
    ax.set_xlim(min(xs) - p, max(xs) + p)
    ax.set_ylim(min(ys) - p, max(ys) + p)
    ax.set_xticks([]); ax.set_yticks([])
    for k in ["top", "bottom", "left", "right"]:
        ax.spines[k].set_visible(True)
        ax.spines[k].set_color(CLR_OURS if emphasis else LIGHT_GRAY)
        ax.spines[k].set_linewidth(2.2 if emphasis else 0.8)

    full_title = f"{title}  ·  Peak ARI {peak_ari:.2f}"
    ax.set_title(full_title, fontsize=10.5, fontweight="bold",
                 color=CLR_OURS if emphasis else "black", pad=6)


def _pick_round(arrays_of_hist, mode="fedioc_peak"):
    """Pick a single round to display across all panels."""
    if mode == "fedioc_peak":
        # FedIoC history is last in our 3-method list
        return int(np.argmax(arrays_of_hist["FedIoC"])) + 1
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None,
                    help="Round to display (1-indexed). Default: FedIoC peak round.")
    ap.add_argument("--capture", type=Path, default=CAPTURE)
    args = ap.parse_args()

    if not args.capture.exists():
        raise SystemExit(f"capture file not found: {args.capture}\n"
                         "Run code/capture_gradients.py first.")

    cap = np.load(args.capture, allow_pickle=True)
    true_labels = cap["true_labels"]
    methods = list(cap["methods"])
    hist = {m: cap[f"{m}_ari_history"] for m in methods}
    peak = {m: float(np.max(hist[m])) for m in methods}

    chosen = args.round if args.round is not None else int(np.argmax(hist["FedIoC"])) + 1
    print(f"[plot] showing round {chosen} (1-indexed) for all panels")
    for m in methods:
        print(f"  {m:8s}  ARI at round {chosen} = {hist[m][chosen-1]:.3f}  "
              f"(peak {peak[m]:.3f})")

    unique_campaigns = np.unique(true_labels)
    palette = _palette_for(unique_campaigns)
    print(f"[plot] palette: " +
          ", ".join(f"{int(c)}->{palette[c]}" for c in unique_campaigns))

    fig = plt.figure(figsize=(11.0, 4.3))
    gs = fig.add_gridspec(1, 3, wspace=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    method_order = ["FedAvg", "FedProx", "FedIoC"]
    method_labels = {"FedAvg":  "(a) FedAvg (no IoC)",
                     "FedProx": "(b) FedProx (no IoC)",
                     "FedIoC":  "(c) FedIoC (ours)"}
    for ax, m in zip(axes, method_order):
        S = cap[f"{m}_S"][chosen - 1]
        L = cap[f"{m}_labels"][chosen - 1]
        _draw_panel(ax, S, L, true_labels, palette,
                    method_labels[m], peak[m],
                    emphasis=(m == "FedIoC"))

    # Bottom legend: one chip per campaign present, then edge proxy
    handles = []
    for c in unique_campaigns:
        name = CTU13_NAMES.get(int(c), f"campaign {int(c)}")
        handles.append(mpatches.Patch(facecolor=palette[c], edgecolor="black",
                                       linewidth=0.6, label=name))
    handles.append(plt.Line2D([0], [0], color="#444444", linewidth=2.5,
                              alpha=0.65,
                              label=r"edge $\propto$ cos$(g_i, g_j)$"))

    fig.legend(handles=handles,
               loc="lower center", ncol=min(len(handles), 7),
               bbox_to_anchor=(0.5, -0.04),
               frameon=False, fontsize=9, columnspacing=1.4,
               handletextpad=0.5)

    fig.text(0.5, -0.105,
             f"CTU-13, seed 42, sample_frac 0.1, round {chosen}. "
             "Nodes = clients, color = dominant ground-truth campaign. "
             r"Dashed hulls = clusters discovered by the server (threshold $\varepsilon=0.50$).",
             ha="center", va="top", fontsize=8.5,
             color=GRAY, style="italic")

    out_png = OUT / "force_graph_real.png"
    out_pdf = OUT / "force_graph_real.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out_png}")
    print(f"[plot] wrote {out_pdf}")


if __name__ == "__main__":
    main()
