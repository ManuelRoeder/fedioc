"""
Publication-quality figures for the FedIoC WAFL paper.

Run:  python plots.py --out ../paper/figures/
"""

import argparse
import json
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch, Rectangle as Rect

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------

mpl.rcParams.update({
    "text.usetex":        False,          # set True if LaTeX is on PATH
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
    "grid.linewidth":     0.5,
    "grid.alpha":         0.35,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
})

# Accessible palette (Wong 2011)
BLUE   = "#0072B2"
ORANGE = "#E69F00"
GREEN  = "#009E73"
GRAY   = "#999999"
RED    = "#D55E00"

# Table-matched colorway (saturated plot versions of rowbase/rowours)
CLR_BASE = "#C8A84B"  # warm amber — baseline methods
CLR_OURS = "#3D7EAA"  # steel blue — FedIoC (ours)

# ---------------------------------------------------------------------------
# Figure 0: System overview
# ---------------------------------------------------------------------------

def _rgba(hex_c, a):
    r, g, b = mcolors.to_rgb(hex_c)
    return (r, g, b, a)


def fig_overview(out_dir: str):
    """Figure 1: FedIoC pipeline overview."""

    fig = plt.figure(figsize=(7.2, 3.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    CAMP_A, CAMP_B = BLUE, ORANGE

    # ── Section headers ──────────────────────────────────────────────────
    for tx, lbl in [
        (1.15, "Federated\nClients"),
        (3.32, "IoC-Distilled\nGradients"),
        (5.72, "Cosine\nSimilarity"),
        (8.47, "Campaign\nAttribution"),
    ]:
        ax.text(tx, 4.93, lbl, ha="center", va="top",
                fontsize=7.5, fontweight="bold", color="#333333",
                linespacing=1.35)

    # ── Client boxes ─────────────────────────────────────────────────────
    bw, bh = 2.05, 1.25
    clients = [
        dict(name="Org 1", col=CAMP_A, ioc="12.3.4.5, .6",
             conf=0.90, camp="A", cy=3.55),
        dict(name="Org 2", col=CAMP_B, ioc="77.8.9.0",
             conf=0.70, camp="B", cy=2.15),
        dict(name="Org 3", col=CAMP_A, ioc="12.3.4.7, .8",
             conf=0.80, camp="A", cy=0.75),
    ]
    for cl in clients:
        cy, col = cl["cy"], cl["col"]
        # rounded box, faint fill, solid border
        ax.add_patch(FancyBboxPatch(
            (0.10, cy), bw, bh, boxstyle="round,pad=0.06",
            facecolor=_rgba(col, 0.11), edgecolor=col,
            linewidth=1.4, zorder=3))
        # solid header strip
        ax.add_patch(Rect(
            (0.10, cy + bh - 0.38), bw, 0.38,
            facecolor=_rgba(col, 0.85), edgecolor="none", zorder=4))
        ax.text(0.10 + bw / 2, cy + bh - 0.19, cl["name"],
                ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white", zorder=5)
        ax.text(0.23, cy + 0.75, "STIX IoC:",
                ha="left", va="center", fontsize=6.8, color="#555555", zorder=5)
        ax.text(0.23, cy + 0.51, cl["ioc"],
                ha="left", va="center", fontsize=6.5,
                color="#333333", fontstyle="italic", zorder=5)
        ax.text(0.23, cy + 0.24,
                f'conf: {cl["conf"]:.2f}  \u00b7  campaign {cl["camp"]}',
                ha="left", va="center", fontsize=6.5,
                color=col, fontweight="bold", zorder=5)

    # ── Gradient arrows (clients -> similarity matrix) ────────────────────
    arr_x0  = 0.10 + bw + 0.06   # 2.21 — right edge of client boxes
    sim_x0  = 4.52                # left edge of similarity matrix
    sim_ch  = 0.82                # matrix cell height
    sim_cy0 = 0.72                # matrix bottom y
    # centre-y of each matrix row (top = Org 1, bottom = Org 3)
    dst_ys = [
        sim_cy0 + 2.5 * sim_ch,   # 2.77
        sim_cy0 + 1.5 * sim_ch,   # 1.95
        sim_cy0 + 0.5 * sim_ch,   # 1.13
    ]
    rads    = [0.22, 0.04, -0.14]
    dy_lbls = [0.28, 0.14, -0.22]

    for i, (cl, yd, rad, dy_l) in enumerate(
            zip(clients, dst_ys, rads, dy_lbls)):
        ys = cl["cy"] + bh / 2
        col = cl["col"]
        ax.annotate("", xy=(sim_x0, yd), xytext=(arr_x0, ys),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.9,
                                   connectionstyle=f"arc3,rad={rad}"),
                    zorder=4)
        mx = (arr_x0 + sim_x0) / 2
        my = (ys + yd) / 2
        ax.text(mx, my + dy_l, rf"$g_{i+1}^{{(t)}}$",
                ha="center", va="center",
                fontsize=9.5, color=col, zorder=5)

    # "no raw IoC" badge
    ax.text(3.28, 0.50, r"$\times$  raw IoC not shared",
            ha="center", va="center", fontsize=6.5,
            color="#cc3333", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff5f5",
                      edgecolor="#dd4444", linewidth=0.7,
                      alpha=0.93, zorder=6))

    # ── Server background box ─────────────────────────────────────────────
    ax.add_patch(FancyBboxPatch(
        (4.36, 0.30), 5.48, 4.42, boxstyle="round,pad=0.08",
        facecolor=_rgba("#888888", 0.05),
        edgecolor=_rgba("#888888", 0.40),
        linewidth=0.9, zorder=2))
    ax.text(7.10, 4.83, "Federation Server",
            ha="center", va="center", fontsize=7.5,
            color="#888888", fontstyle="italic")
    ax.text(7.10, 4.62,
            r"AgglomerativeCluster (complete linkage, $\varepsilon{=}0.50$)",
            ha="center", va="center", fontsize=5.5,
            color="#aaaaaa", fontstyle="italic")

    # ── Cosine similarity matrix ──────────────────────────────────────────
    sim_cw   = 0.82
    sim_data = np.array([[1.00, 0.18, 0.81],
                         [0.18, 1.00, 0.15],
                         [0.81, 0.15, 1.00]])
    cmap_sim = mcolors.LinearSegmentedColormap.from_list(
        "_sim", ["#edf3fa", BLUE], N=256)

    for r in range(3):
        for c in range(3):
            v = sim_data[r, c]
            ax.add_patch(Rect(
                (sim_x0 + c * sim_cw, sim_cy0 + (2 - r) * sim_ch),
                sim_cw, sim_ch,
                facecolor=cmap_sim(v), edgecolor="white",
                linewidth=1.2, zorder=4))
            ax.text(sim_x0 + c * sim_cw + sim_cw / 2,
                    sim_cy0 + (2 - r) * sim_ch + sim_ch / 2,
                    f"{v:.2f}", ha="center", va="center",
                    fontsize=7.0, zorder=5,
                    color="white" if v > 0.55 else "#555555",
                    fontweight="bold" if v > 0.55 else "normal")

    for j, cl in enumerate(clients):
        ax.text(sim_x0 + j * sim_cw + sim_cw / 2,
                sim_cy0 + 3 * sim_ch + 0.08,
                f"Org {j + 1}", ha="center", va="bottom",
                fontsize=6.5, color=cl["col"], fontweight="bold")
        ax.text(sim_x0 - 0.08,
                sim_cy0 + (2 - j) * sim_ch + sim_ch / 2,
                f"Org {j + 1}", ha="right", va="center",
                fontsize=6.5, color=cl["col"], fontweight="bold")

    ax.text(sim_x0 + 1.5 * sim_cw, sim_cy0 + 3 * sim_ch + 0.32,
            "Cosine Similarity", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color="#444444")

    # ── Fork arrows: matrix centre -> two campaign groups ─────────────────
    mat_right = sim_x0 + 3 * sim_cw          # 6.98
    mat_cy    = sim_cy0 + 1.5 * sim_ch       # 1.95 — matrix vertical centre
    grp_x     = 7.30

    for yd, rad in [(3.10, -0.28), (1.38, 0.28)]:
        ax.annotate("", xy=(grp_x, yd),
                    xytext=(mat_right + 0.04, mat_cy),
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=1.3,
                                   connectionstyle=f"arc3,rad={rad}"),
                    zorder=4)

    # ── Campaign group boxes ──────────────────────────────────────────────
    gw = 2.40
    groups = [
        dict(col=CAMP_A, title="Campaign A", body="Orgs 1 & 3",
             sub=r"$\cos(g_1,\,g_3)=0.81$",
             metric="Peak ARI\u2009=\u20090.69", gy=2.45, gh=1.72),
        dict(col=CAMP_B, title="Campaign B", body="Org 2",
             sub=r"$\cos(g_2,\,g_1)=0.18$",
             metric="NMI\u2009=\u20090.79", gy=0.46, gh=1.72),
    ]
    for g in groups:
        gy, gh, col = g["gy"], g["gh"], g["col"]
        ax.add_patch(FancyBboxPatch(
            (grp_x, gy), gw, gh, boxstyle="round,pad=0.06",
            facecolor=_rgba(col, 0.12), edgecolor=col,
            linewidth=1.5, zorder=4))
        cx = grp_x + gw / 2
        ax.text(cx, gy + gh - 0.23, g["title"],
                ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=col, zorder=5)
        ax.text(cx, gy + gh * 0.58, g["body"],
                ha="center", va="center",
                fontsize=7.5, color="#333333", zorder=5)
        ax.text(cx, gy + gh * 0.36, g["sub"],
                ha="center", va="center",
                fontsize=7.0, color=col, zorder=5)
        ax.text(cx, gy + 0.23, g["metric"],
                ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=col, zorder=5)

    # ── Bottom privacy note ───────────────────────────────────────────────
    ax.text(5.60, 0.07,
            "Raw IoC never transmitted \u2014 gradients only",
            ha="center", va="bottom", fontsize=6.5,
            color="#888888", fontstyle="italic")

    path = os.path.join(out_dir, "overview.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print(f"  Saved {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experimental data (eps=0.50 run, 15 rounds, 10 clients, sample_frac=0.1)
# ---------------------------------------------------------------------------

ROUNDS = np.arange(1, 16)

# Per-round data from seed=42, two-pass FedIoC, lambda=1.0, 15 rounds, 10 clients, sample_frac=0.1
# peak_ari=0.8308, mean_ari_early(R1-7)=0.6742, final_f1=0.5268, final_nmi=0.7905
FEDIOC_ARI = np.array([
    0.403, 0.617, 0.831, 0.692, 0.559,
    0.809, 0.809, 0.559, 0.403, 0.403,
    0.000, 0.000, 0.000, 0.000, 0.000,
])
FEDIOC_NMI = np.array([
    0.8203, 0.8203, 0.8203, 0.8203, 0.8203,
    0.7905, 0.7905, 0.7905, 0.7905, 0.7905,
    0.7905, 0.7905, 0.7905, 0.7905, 0.7905,
])
FEDIOC_F1 = np.array([
    0.4925, 0.4986, 0.5023, 0.5050, 0.5070,
    0.5099, 0.5119, 0.5148, 0.5168, 0.5187,
    0.5207, 0.5227, 0.5246, 0.5261, 0.5268,
])

# FedAvg per-round ARI: seed=42, 15 rounds
# peak_ari=0.6925, mean_ari_early(R1-7)=0.4464
FEDAVG_ARI = np.array([
    0.220, 0.403, 0.338, 0.692, 0.220,
    0.559, 0.692, 0.559, 0.220, 0.220,
    0.220, 0.220, 0.000, 0.000, 0.000,
])
FEDAVG_NMI = np.full(15, 0.79)
FEDAVG_F1  = np.array([
    0.4865, 0.4884, 0.4898, 0.4915, 0.4943,
    0.4957, 0.4976, 0.5016, 0.5035, 0.5059,
    0.5096, 0.5136, 0.5179, 0.5215, 0.5350,
])

DETECTION_WINDOW = (ROUNDS >= 1) & (ROUNDS <= 7)


# ---------------------------------------------------------------------------
# Figure 1: ARI / NMI / Staleness — main results figure
# ---------------------------------------------------------------------------

def fig_ari_rounds(out_dir: str, results_file: str = None,
                   seed: int = 42, suffix: str = ""):
    # Load per-round ARI from multiseed results file when available;
    # fall back to hardcoded CTU-13 seed=42 arrays otherwise.
    fedioc_ari, fedavg_ari, fedioc_nmi = FEDIOC_ARI, FEDAVG_ARI, FEDIOC_NMI
    if results_file and os.path.exists(results_file):
        with open(results_file) as f:
            data = json.load(f)
        fi = data.get(f"FedIoC (ours)__seed{seed}", {})
        fa = data.get(f"FedAvg__seed{seed}", {})
        hist_fi = fi.get("ari_history", [])
        hist_fa = fa.get("ari_history", [])
        if len(hist_fi) == 15 and len(hist_fa) == 15:
            fedioc_ari = np.array(hist_fi)
            fedavg_ari = np.array(hist_fa)
            fedioc_nmi = np.full(15, fi.get("nmi", 0.79))

    fig, ax = plt.subplots(figsize=(6.5, 3.6))

    # --- detection window shading ---
    ax.axvspan(0.5, 7.5, color=CLR_OURS, alpha=0.06, zorder=0, label="_nolegend_")
    ax.text(4.0, 0.88, "detection\nwindow", ha="center", va="top",
            fontsize=8, color=CLR_OURS, alpha=0.7, style="italic")

    # --- FedAvg ARI (flat reference) ---
    ax.plot(ROUNDS, fedavg_ari, color=CLR_BASE, linewidth=1.2,
            linestyle="--", zorder=3, label="FedAvg ARI")

    # --- FedIoC NMI ---
    ax.plot(ROUNDS, fedioc_nmi, color=ORANGE, linewidth=1.6,
            linestyle="-.", marker="s", markersize=4, zorder=4, label="FedIoC NMI")

    # --- FedIoC ARI ---
    ax.plot(ROUNDS, fedioc_ari, color=CLR_OURS, linewidth=2.0,
            linestyle="-", marker="o", markersize=5, zorder=5, label="FedIoC ARI")

    # --- peak annotation ---
    peak_r = int(np.argmax(fedioc_ari)) + 1
    peak_v = fedioc_ari[peak_r - 1]
    ax.annotate(f"Peak ARI = {peak_v:.2f}",
                xy=(peak_r, peak_v), xytext=(peak_r + 2.0, peak_v - 0.14),
                fontsize=8, color=CLR_OURS,
                arrowprops=dict(arrowstyle="-|>", color=CLR_OURS,
                                lw=0.8, mutation_scale=10),
                ha="left")

    # --- axes ---
    ax.set_xlabel("Federation Round")
    ax.set_ylabel("Cluster Quality (ARI / NMI)")
    ax.set_xlim(0.3, 15.7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(ROUNDS)
    ax.grid(axis="y", zorder=0)

    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc", ncol=2)

    plt.tight_layout()
    path = os.path.join(out_dir, f"ari_rounds{suffix}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print(f"  Saved {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: F1 comparison — FedIoC vs FedAvg over rounds
# ---------------------------------------------------------------------------

def fig_f1_rounds(out_dir: str, suffix: str = ""):
    fig, ax = plt.subplots(figsize=(4.5, 2.8))

    ax.plot(ROUNDS, FEDAVG_F1, color=CLR_BASE, linewidth=1.4, linestyle="--",
            marker="^", markersize=4, label="FedAvg")
    ax.plot(ROUNDS, FEDIOC_F1, color=CLR_OURS, linewidth=1.8, linestyle="-",
            marker="o", markersize=4.5, label="FedIoC (ours)")

    ax.axhline(0.50, color="#cccccc", linewidth=0.8, linestyle=":")
    ax.text(15.4, 0.502, "0.50", fontsize=7.5, color="#aaaaaa", va="bottom")

    ax.set_xlabel("Federation Round")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(0.3, 15.7)
    ax.set_ylim(0.46, 0.55)
    ax.set_xticks(ROUNDS)
    ax.grid(axis="y")
    ax.legend(framealpha=0.9, edgecolor="#cccccc")

    plt.tight_layout()
    path = os.path.join(out_dir, f"f1_rounds{suffix}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print(f"  Saved {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Method comparison — grouped bar chart
# ---------------------------------------------------------------------------

MULTISEED_RESULTS_FILE   = "multiseed_ctu13.json"
SENSITIVITY_RESULTS_FILE = "sensitivity_ctu13.json"


# ---------------------------------------------------------------------------
# Figure 5: Sensitivity analysis — λ / α / ε (Appendix D.1)
# ---------------------------------------------------------------------------

def fig_sensitivity(out_dir: str,
                    results_file: str = SENSITIVITY_RESULTS_FILE,
                    suffix: str = ""):
    if not os.path.exists(results_file):
        print(f"  Skipping fig_sensitivity: {results_file} not found. "
              "Run run_sensitivity.py first.")
        return

    with open(results_file) as f:
        data = json.load(f)

    summary = data.get("_summary", {})
    if not summary:
        print("  Skipping fig_sensitivity: _summary block missing.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0),
                              gridspec_kw={"wspace": 0.42})

    panels = [
        ("lambda",  summary.get("lambda_values",  []), r"Contrastive weight $\lambda$"),
        ("tau",     summary.get("tau_values",     []), r"Temperature $\tau$"),
        ("epsilon", summary.get("epsilon_values", []), r"Clustering threshold $\varepsilon$"),
    ]
    colors_panel = [BLUE, GREEN, ORANGE]
    defaults = {"lambda": 1.0, "tau": 0.10, "epsilon": 0.50}

    for ax, (param, xvals, xlabel), color in zip(axes, panels, colors_panel):
        param_data = summary.get(param, {})
        xs, ymeans, ystds = [], [], []
        for v in xvals:
            entry = param_data.get(str(v), {})
            if entry:
                xs.append(v)
                ymeans.append(entry.get("mean_ari_early_mean", 0.0))
                ystds.append(entry.get("mean_ari_early_std",  0.0))

        if not xs:
            ax.set_visible(False)
            continue

        xs      = np.array(xs)
        ymeans  = np.array(ymeans)
        ystds   = np.array(ystds)

        ax.plot(xs, ymeans, color=color, linewidth=2.0,
                marker="o", markersize=5, zorder=4)
        ax.fill_between(xs, ymeans - ystds, ymeans + ystds,
                        color=color, alpha=0.18, zorder=3)

        default_v = defaults.get(param)
        if default_v is not None and default_v in list(xs):
            ax.axvline(default_v, color=GRAY, linewidth=0.9,
                       linestyle="--", zorder=2)
            ax.text(default_v, 0, "default", ha="center", va="bottom",
                    fontsize=7, color=GRAY, style="italic")

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean ARI (R1–7)" if ax is axes[0] else "")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")

    fig.suptitle("Sensitivity Analysis — Mean Early-Window ARI", fontsize=10, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, f"sensitivity{suffix}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print(f"  Saved {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Multi-seed comparison with error bars (replaces Table 1 figure)
# ---------------------------------------------------------------------------

def fig_comparison_multiseed(out_dir: str,
                              results_file: str = MULTISEED_RESULTS_FILE,
                              suffix: str = ""):
    if not os.path.exists(results_file):
        print(f"  Skipping fig_comparison_multiseed: {results_file} not found. "
              "Run run_multiseed.py first.")
        return

    with open(results_file) as f:
        data = json.load(f)

    summary = data.get("_summary", {})
    if not summary:
        print("  Skipping fig_comparison_multiseed: _summary block missing.")
        return

    method_order = [
        "Local-only", "FedAvg", "FedProx",
        "FedProx+IoC", "FedAvg+SupCon-lbl", "FedIoC (ours)",
    ]
    display_labels = {
        "FedAvg":            "FedAvg",
        "FedProx":           "FedProx",
        "FedProx+IoC":       "FedProx\n+IoC",
        "Local-only":        "Local\nonly",
        "FedAvg+SupCon-lbl": "SupCon\n-label",
        "FedIoC (ours)":     "FedIoC\n(ours)",
    }
    # Family coloring (matches Table 1 row colors): amber = base / non-IoC,
    # blue = contrastive/IoC. No single method is highlighted -- the reframe
    # presents the unregularized methods as statistically comparable.
    BASE_METHODS = {"Local-only", "FedAvg", "FedProx"}

    methods   = [m for m in method_order if m in summary]
    labels    = [display_labels.get(m, m) for m in methods]
    bar_color = [CLR_BASE if m in BASE_METHODS else CLR_OURS for m in methods]
    n = len(methods)

    def _get(m, key, default=0.0):
        return summary[m].get(key, default)

    peak_mean  = [_get(m, "peak_ari_mean")       for m in methods]
    peak_std   = [_get(m, "peak_ari_std")         for m in methods]
    early_mean = [_get(m, "mean_ari_early_mean")  for m in methods]
    early_std  = [_get(m, "mean_ari_early_std")   for m in methods]
    f1_mean    = [_get(m, "f1_mean")              for m in methods]
    f1_std     = [_get(m, "f1_std")               for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6),
                              gridspec_kw={"wspace": 0.38})
    x = np.arange(n)
    w = 0.36
    err_kw = dict(fmt="none", capsize=3, capthick=0.8, elinewidth=0.8, color="#444444")

    # ---- panel A: ARI ----
    ax = axes[0]
    bars1 = ax.bar(x - w/2, peak_mean,  width=w, color=bar_color, alpha=0.88, zorder=3)
    bars2 = ax.bar(x + w/2, early_mean, width=w, color=bar_color, alpha=0.52, zorder=3)
    ax.errorbar(x - w/2, peak_mean,  yerr=peak_std,  **err_kw)
    ax.errorbar(x + w/2, early_mean, yerr=early_std, **err_kw)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        if h > 0.02:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=6.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Cluster Quality (ARI)")
    ax.set_ylim(0, 1.12)
    ax.set_title("(a) Campaign Detection", fontsize=10)
    peak_patch  = mpatches.Patch(facecolor=CLR_BASE, alpha=0.88, label="Peak ARI")
    early_patch = mpatches.Patch(facecolor=CLR_BASE, alpha=0.52, label="Mean ARI (R1–7)")
    ax.legend(handles=[peak_patch, early_patch], fontsize=8,
              framealpha=0.9, edgecolor="#cccccc")
    ax.grid(axis="y", zorder=0)

    # ---- panel B: F1 ----
    ax2 = axes[1]
    bars3 = ax2.bar(x, f1_mean, color=bar_color, alpha=0.88, zorder=3)
    ax2.errorbar(x, f1_mean, yerr=f1_std, **err_kw)

    for bar, h in zip(bars3, f1_mean):
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                 f"{h:.2f}", ha="center", va="bottom", fontsize=6.0)

    ax2.axhline(0.50, color="#cccccc", linewidth=0.8, linestyle=":")
    ax2.text(n - 0.5, 0.503, "0.50", fontsize=7, color="#aaaaaa")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("Macro-F1")
    ax2.set_ylim(0, 0.65)
    ax2.set_title("(b) Detection Performance", fontsize=10)
    ax2.grid(axis="y", zorder=0)

    fig.text(0.5, -0.03,
             "Error bars = ±1 SD across 3 seeds.  Amber = base methods, blue = contrastive/IoC.",
             ha="center", fontsize=7.5, color="#555555")

    path = os.path.join(out_dir, f"comparison_multiseed{suffix}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    print(f"  Saved {path}")
    plt.close(fig)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="../paper/figures/",
                        help="Output directory for figures")
    parser.add_argument("--dataset", default="ctu13",
                        choices=["ctu13", "unswnb15"],
                        help="Dataset to generate figures for (default: ctu13)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Reference seed for per-round ARI figure (default: 42)")
    parser.add_argument("--multiseed_file",   default=None,
                        help="Override multiseed results JSON path")
    parser.add_argument("--sensitivity_file", default=None,
                        help="Override sensitivity results JSON path")
    args = parser.parse_args()

    # Derive default file names from dataset when not overridden
    suffix = "" if args.dataset == "ctu13" else f"_{args.dataset}"
    multiseed_file   = args.multiseed_file   or f"multiseed_{args.dataset}.json"
    sensitivity_file = args.sensitivity_file or f"sensitivity_{args.dataset}.json"

    os.makedirs(args.out, exist_ok=True)
    print(f"Generating figures -> {args.out}  [dataset={args.dataset}, seed={args.seed}]")

    if args.dataset == "ctu13":
        fig_overview(args.out)
        fig_ari_rounds(args.out, results_file=multiseed_file,
                       seed=args.seed, suffix=suffix)
        fig_f1_rounds(args.out, suffix=suffix)
    else:
        fig_ari_rounds(args.out, results_file=multiseed_file,
                       seed=args.seed, suffix=suffix)

    # Post-experiment figures (generated after running run_multiseed / run_sensitivity)
    fig_comparison_multiseed(args.out, results_file=multiseed_file, suffix=suffix)
    fig_sensitivity(args.out, results_file=sensitivity_file, suffix=suffix)

    print("Done.")
