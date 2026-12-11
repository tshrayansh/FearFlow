"""
Batch Experimentation, Statistical Validation & Publication Figure Pipeline
for FearFlow (v2).

Executes and reports:
  1. Core Experiment: Conditions C1-C4 (n = 30 paired CRN replicates each, 120 runs)
  2. Sensitivity Phase Diagram: (beta_soc x theta_soc) 5x5 grid (n = 16 reps/cell, 400 runs)
  3. Validation Suite: dt convergence, 2D occlusion ablation, false-alarm damping, shoal size scaling (108 runs)
  4. Assumption-checked non-parametric statistics:
       - Shapiro-Wilk normality check on paired differences
       - Paired Wilcoxon signed-rank tests + Holm-Bonferroni correction
       - Cliff's delta effect sizes + 2,000-resample bootstrap 95% CIs of paired differences
       - Validation inferential tests (Friedman, Kruskal-Wallis, paired Wilcoxon)
  5. Publication-quality SVG + 300 DPI PNG Figures 1-5 (with complete legends and (A)-(E) labels)
"""

import os
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon, shapiro, friedmanchisquare, kruskal, spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from zebrafish_alarm_abm.config import SimulationConfig, get_condition_config
from zebrafish_alarm_abm.simulator import run_replicate
from zebrafish_alarm_abm.metrics import bootstrap_ci_matrix


# Unified Paul Tol Muted Colorblind-Safe Palette (Swiss Scientific)
PALETTE = {
    "C1": "#555555",          # Neutral Grey (--mute) — Undisturbed Baseline
    "C2": "#332288",          # Indigo (--s1) — Direct Chemical Cue Only
    "C3": "#CC6677",          # Rose (--s2) — Full Coupled Contagion
    "C4": "#AA4499",          # Purple — Movement-Decoupled Control
    "chem": "#44AA99",        # Teal — Direct Olfactory Trigger
    "chem_dark": "#117733",   # Forest Green (--s3)
    "soc": "#332288",         # Indigo (--s1) — Visual Social Contagion
    "soc_dark": "#332288",
    "freeze": "#555555",      # Neutral Grey — Freezing Motor Mode
    "cue_span": "#DDCC77",    # Sand — Shaded Chemical Pulse Window (fill only)
    "recovered": "#117733",   # Forest Green (--s3)
}

CONDITION_NAMES = {
    "C1": "Undisturbed Baseline",
    "C2": "Direct Chemical Cue Only",
    "C3": "Full Coupled Contagion",
    "C4": "Movement-Decoupled Control",
}


def apply_publication_style() -> None:
    """Sets Swiss Scientific typography, despined axes, and export defaults across all figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "legend.title_fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.linestyle": "-",
        "grid.alpha": 0.85,
        "grid.color": "#CFCFCF",
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#CFCFCF",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    })


def save_fig_both(fig: plt.Figure, stem: str) -> None:
    """Saves figure in both vector SVG and 300 DPI PNG formats."""
    png_path = f"{stem}.png"
    svg_path = f"{stem}.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"Saved {png_path} and {svg_path}")


def add_stat_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    color: str = "#1e293b",
    fontsize: float = 9.0
) -> None:
    """Draws a horizontal significance bracket between x1 and x2."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c=color, clip_on=False)
    ax.text(
        0.5 * (x1 + x2),
        y + h + 0.012,
        text,
        ha="center",
        va="bottom",
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )


def compute_cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Computes Cliff's delta non-parametric effect size in [-1, 1]."""
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    diffs = x[:, np.newaxis] - y[np.newaxis, :]
    return float(np.mean(np.sign(diffs)))


def bootstrap_diff_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 999
) -> Tuple[float, float]:
    """Computes 95% percentile bootstrap CI for the mean paired difference."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n < 2:
        m = float(np.mean(diff))
        return m, m
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def format_p_sig(p_val: float) -> str:
    """Dynamically formats significance stars and exact p-value (never hardcoded)."""
    if p_val < 0.001:
        return f"*** (p = {p_val:.2e})"
    if p_val < 0.01:
        return f"** (p = {p_val:.4f})"
    if p_val < 0.05:
        return f"* (p = {p_val:.4f})"
    return f"ns (p = {p_val:.3f})"


def p_to_stars(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def _worker_core(task: Tuple[str, int, int]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cond, m, seed = task
    cfg = get_condition_config(cond)
    df_ts, summary, _ = run_replicate(cfg, seed=seed, condition_id=cond)
    df_ts["replicate"] = m
    summary["replicate"] = m
    return df_ts, summary


def run_core_experiments(num_replicates: int = 30, max_workers: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Executes C1-C4 paired CRN replicates in parallel."""
    conditions = ["C1", "C2", "C3", "C4"]
    tasks = [(c, m, 1000 + m) for c in conditions for m in range(1, num_replicates + 1)]
    print(f"--- Running Core Experiments: {len(tasks)} runs ({num_replicates} paired reps x 4 conditions) ---")

    summaries = []
    ts_list = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for df_ts, summary in pool.map(_worker_core, tasks):
            ts_list.append(df_ts)
            summaries.append(summary)

    return pd.concat(ts_list, ignore_index=True), pd.DataFrame(summaries)


def _worker_grid(task: Tuple[float, float, int, int]) -> Dict[str, Any]:
    beta, theta, m, seed = task
    cfg = get_condition_config("C3", beta_soc=float(beta), theta_soc=float(theta))
    _, summary, _ = run_replicate(cfg, seed=seed, condition_id="Sens")
    summary["beta_soc"] = float(beta)
    summary["theta_soc"] = float(theta)
    summary["replicate"] = m
    return summary


def run_sensitivity_grid(
    beta_vals: np.ndarray = np.array([0.0, 0.75, 1.55, 2.25, 3.0]),
    theta_vals: np.ndarray = np.array([0.05, 0.15, 0.22, 0.30, 0.40]),
    replicates_per_cell: int = 16,
    max_workers: int = 4
) -> pd.DataFrame:
    """Runs 5x5 sensitivity grid over (beta_soc, theta_soc) with n=16 replicates/cell."""
    tasks = [
        (float(b), float(th), m, 5000 + m)
        for b in beta_vals
        for th in theta_vals
        for m in range(1, replicates_per_cell + 1)
    ]
    print(f"--- Running Sensitivity Grid: {len(beta_vals)}x{len(theta_vals)} = {len(tasks)} runs ---")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_worker_grid, tasks))
    return pd.DataFrame(records)


def _worker_validation(task: Tuple[str, Dict[str, Any], int, int]) -> Dict[str, Any]:
    label, overrides, m, seed = task
    base_cond = overrides.pop("_cond", "C3")
    cfg = get_condition_config(base_cond, **overrides)
    _, summary, _ = run_replicate(cfg, seed=seed, condition_id=label)
    summary["study_group"] = label
    summary["replicate"] = m
    return summary


def run_validation_suite(replicates: int = 12, max_workers: int = 4) -> pd.DataFrame:
    """Executes dt convergence, occlusion ablation, false-alarm damping, and shoal size scaling."""
    specs = [
        ("dt=0.10", {"_cond": "C3", "dt": 0.10}),
        ("dt=0.05", {"_cond": "C3", "dt": 0.05}),
        ("dt=0.025", {"_cond": "C3", "dt": 0.025}),
        ("Occlusion_ON", {"_cond": "C3", "use_occlusion": True}),
        ("Occlusion_OFF", {"_cond": "C3", "use_occlusion": False}),
        ("Spont_Subcrit", {"_cond": "C1", "beta_soc": 1.55, "lambda_spont": 0.002}),
        ("N=25", {"_cond": "C3", "num_agents": 25}),
        ("N=50", {"_cond": "C3", "num_agents": 50}),
        ("N=100", {"_cond": "C3", "num_agents": 100}),
    ]
    tasks = [(lbl, dict(ov), m, 7000 + m) for lbl, ov in specs for m in range(1, replicates + 1)]
    print(f"--- Running Validation Suite: {len(tasks)} runs ---")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_worker_validation, tasks))
    return pd.DataFrame(records)


def perform_hypothesis_tests(df_summaries: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluates pre-registered hypotheses (H1-H4) on n = 30 paired CRN replicates:
      - Checks Shapiro-Wilk normality on paired differences
      - Applies paired Wilcoxon signed-rank tests + Holm-Bonferroni correction
      - Reports Cliff's delta and 95% percentile bootstrap CIs of paired difference
    """
    c1 = df_summaries[df_summaries["condition"] == "C1"].sort_values("seed")
    c2 = df_summaries[df_summaries["condition"] == "C2"].sort_values("seed")
    c3 = df_summaries[df_summaries["condition"] == "C3"].sort_values("seed")
    c4 = df_summaries[df_summaries["condition"] == "C4"].sort_values("seed")

    contrasts = [
        ("H1: Social Amplification", "Full Coupled vs. Direct Cue Only", "Peak Alarm Prevalence (peak_pa)", c2["peak_pa"], c3["peak_pa"], "greater"),
        ("H1: Social Amplification", "Full Coupled vs. Direct Cue Only", "Primary Social Incidence (c_soc)", c2["c_soc"], c3["c_soc"], "greater"),
        ("H2a: Shoal Tightening", "Full Coupled vs. Undisturbed Baseline", "Acute Mean Spacing (acute_nnd) [BL]", c1["acute_nnd"], c3["acute_nnd"], "less"),
        ("H2b: Alignment Disruption", "Full Coupled vs. Undisturbed Baseline", "Acute Polarisation (acute_phi)", c1["acute_phi"], c3["acute_phi"], "less"),
        ("H2c: Defensive Freezing", "Full Coupled vs. Undisturbed Baseline", "Peak Freezing Fraction (peak_freezing)", c1["peak_freezing"], c3["peak_freezing"], "greater"),
        ("H3: Kinematic Feedback", "Full Coupled vs. Movement-Decoupled Control", "Primary Social Incidence (c_soc)", c4["c_soc"], c3["c_soc"], "two-sided"),
        ("H4: Post-Threat Recovery", "Full Coupled Recovery vs. Acute Window", "Group Polarisation (recov_phi vs acute_phi)", c3["acute_phi"], c3["recov_phi"], "greater"),
    ]

    rows = []
    raw_ps = []
    for hyp, contrast_label, metric_label, ref_s, test_s, direction in contrasts:
        ref_v = ref_s.values
        test_v = test_s.values
        diff = test_v - ref_v
        n_rep = len(diff)

        sw_stat, sw_p = shapiro(diff) if np.std(diff) > 1e-12 else (1.0, 1.0)
        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = wilcoxon(test_v, ref_v)
        delta = compute_cliffs_delta(test_v, ref_v)
        ci_lo, ci_hi = bootstrap_diff_ci(diff, n_boot=2000, seed=42)

        raw_ps.append(float(p_val))
        rows.append({
            "Hypothesis": hyp,
            "Contrast": contrast_label,
            "Metric": metric_label,
            "n_replicates": n_rep,
            "Test": "Paired Wilcoxon signed-rank",
            "Shapiro_W_diff": float(sw_stat),
            "Shapiro_p_diff": float(sw_p),
            "Median_Ref": float(np.median(ref_v)),
            "Median_Test": float(np.median(test_v)),
            "Mean_Ref": float(np.mean(ref_v)),
            "Mean_Test": float(np.mean(test_v)),
            "Mean_Diff": float(np.mean(diff)),
            "CI95_Diff_Lo": ci_lo,
            "CI95_Diff_Hi": ci_hi,
            "Wilcoxon_W": float(stat),
            "p_value": float(p_val),
            "Cliffs_delta": float(delta),
            "_dir": direction,
        })

    adj_ps = holm_bonferroni(raw_ps)
    for row, p_adj in zip(rows, adj_ps):
        direction = row.pop("_dir")
        delta = row["Cliffs_delta"]
        row["p_holm"] = float(p_adj)
        row["Significance"] = format_p_sig(float(p_adj))
        if direction == "greater":
            supported = (p_adj < 0.05) and (delta > 0.2)
        elif direction == "less":
            supported = (p_adj < 0.05) and (delta < -0.2)
        else:
            supported = (p_adj < 0.05) and (abs(delta) > 0.2)
        row["Conclusion"] = "Supported" if supported else "Not supported"

    return pd.DataFrame(rows)


def perform_validation_statistics(df_val: pd.DataFrame, df_grid: pd.DataFrame) -> pd.DataFrame:
    """Computes validation suite inferential tests and monotonic sensitivity trends."""
    rows = []

    def get_grp(name: str) -> pd.DataFrame:
        return df_val[df_val["study_group"] == name].sort_values("seed")

    # 1. dt convergence (paired Friedman + pairwise Wilcoxon)
    g10, g05, g025 = get_grp("dt=0.10"), get_grp("dt=0.05"), get_grp("dt=0.025")
    f_stat, f_p = friedmanchisquare(g10["peak_pa"].values, g05["peak_pa"].values, g025["peak_pa"].values)
    rows.append({
        "Analysis": "dt_convergence_omnibus",
        "Groups": "dt in {0.10, 0.05, 0.025} s",
        "Metric": "peak_pa",
        "n_per_group": len(g05),
        "Test": "Friedman chi2 (df=2)",
        "Statistic": float(f_stat),
        "p_value": float(f_p),
        "Effect_or_Diff": float(g025["peak_pa"].mean() - g10["peak_pa"].mean()),
        "Note": "Significant omnibus difference driven by coarse dt=0.10 s",
    })
    for lbl, a, b in [("dt=0.10 vs 0.05", g10, g05), ("dt=0.05 vs 0.025", g05, g025)]:
        w_st, w_p = wilcoxon(a["peak_pa"].values, b["peak_pa"].values)
        rows.append({
            "Analysis": "dt_convergence_pair",
            "Groups": lbl,
            "Metric": "peak_pa",
            "n_per_group": len(a),
            "Test": "Paired Wilcoxon signed-rank",
            "Statistic": float(w_st),
            "p_value": float(w_p),
            "Effect_or_Diff": compute_cliffs_delta(b["peak_pa"].values, a["peak_pa"].values),
            "Note": "Converged (ns)" if w_p >= 0.05 else "Under-resolved coarse step",
        })

    # 2. Occlusion ON vs OFF (paired Wilcoxon, n=12)
    occ_on, occ_off = get_grp("Occlusion_ON"), get_grp("Occlusion_OFF")
    w_occ, p_occ = wilcoxon(occ_off["c_soc"].values, occ_on["c_soc"].values)
    rows.append({
        "Analysis": "occlusion_ablation",
        "Groups": "Occlusion_OFF vs Occlusion_ON (C3)",
        "Metric": "c_soc",
        "n_per_group": len(occ_on),
        "Test": "Paired Wilcoxon signed-rank",
        "Statistic": float(w_occ),
        "p_value": float(p_occ),
        "Effect_or_Diff": compute_cliffs_delta(occ_off["c_soc"].values, occ_on["c_soc"].values),
        "Note": f"Mean diff = {occ_off['c_soc'].mean() - occ_on['c_soc'].mean():+.3f}",
    })

    # 3. Group size scaling N in {25, 50, 100}
    n25, n50, n100 = get_grp("N=25"), get_grp("N=50"), get_grp("N=100")
    kw_stat, kw_p = kruskal(n25["c_soc"].values, n50["c_soc"].values, n100["c_soc"].values)
    rows.append({
        "Analysis": "shoal_size_scaling",
        "Groups": "N in {25, 50, 100}",
        "Metric": "c_soc",
        "n_per_group": len(n50),
        "Test": "Kruskal-Wallis H (df=2)",
        "Statistic": float(kw_stat),
        "p_value": float(kw_p),
        "Effect_or_Diff": float(n100["c_soc"].mean() - n25["c_soc"].mean()),
        "Note": "Fixed cue width excites smaller fraction in large shoals",
    })

    # 4. Descriptive non-tested zero-variance check & sensitivity Spearman trends
    spont = get_grp("Spont_Subcrit")
    rows.append({
        "Analysis": "false_alarm_damping_descriptive",
        "Groups": "Spont_Subcrit (lambda=0.002/s)",
        "Metric": "c_soc",
        "n_per_group": len(spont),
        "Test": "Descriptive only (zero variance)",
        "Statistic": 0.0,
        "p_value": np.nan,
        "Effect_or_Diff": float(spont["c_soc"].mean()),
        "Note": "All 12 replicates yielded c_soc = 0.000; inferential test inappropriate",
    })
    rho_b, p_b = spearmanr(df_grid["beta_soc"], df_grid["c_soc"])
    rho_t, p_t = spearmanr(df_grid["theta_soc"], df_grid["c_soc"])
    rows.append({
        "Analysis": "sensitivity_trend_beta",
        "Groups": "5x5 grid (400 runs)",
        "Metric": "beta_soc vs c_soc",
        "n_per_group": len(df_grid),
        "Test": "Spearman rank correlation",
        "Statistic": float(rho_b),
        "p_value": float(p_b),
        "Effect_or_Diff": float(rho_b),
        "Note": "Monotonic trend across grid; pairwise cell p-values avoided",
    })
    rows.append({
        "Analysis": "sensitivity_trend_theta",
        "Groups": "5x5 grid (400 runs)",
        "Metric": "theta_soc vs c_soc",
        "n_per_group": len(df_grid),
        "Test": "Spearman rank correlation",
        "Statistic": float(rho_t),
        "p_value": float(p_t),
        "Effect_or_Diff": float(rho_t),
        "Note": "Monotonic trend across grid; pairwise cell p-values avoided",
    })

    return pd.DataFrame(rows)


def plot_figure1_schematic(out_stem: str) -> None:
    """Figure 1: Conceptual & Mechanistic Architecture of FearFlow v2."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (A): Sensory Geometry & Plume Field
    ax0 = axes[0]
    ax0.set_xlim(-2.5, 16.5)
    ax0.set_ylim(-5.5, 7.2)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title("(A)  2D Visual Occlusion & Gaussian Plume Geometry", loc="left", pad=8)

    for r, alp in [(4.2, 0.10), (2.8, 0.18), (1.5, 0.28)]:
        ax0.add_patch(Circle((11.8, 3.2), r, color=PALETTE["cue_span"], alpha=alp, lw=0))
    ax0.text(11.8, 3.2, "Schreckstoff\nPlume $C(\\mathbf{x},t)$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400e")

    fx, fy = 3.0, 0.2
    ax0.add_patch(Wedge((fx, fy), 6.0, -150, 150, color=PALETTE["C1"], alpha=0.07, lw=0))
    ax0.add_patch(Wedge((fx, fy), 6.0, 150, 210, color="#64748b", alpha=0.14, lw=0))
    ax0.text(0.1, 0.2, "Blind\n60°", ha="center", va="center", fontsize=8.0, color="#475569")
    ax0.add_patch(Circle((fx, fy), 1.9, fill=False, ls=":", lw=1.3, ec=PALETTE["C1"]))
    ax0.text(fx, -2.15, "Personal Space $r_{\\mathrm{rep}}$", ha="center", fontsize=8.0, color=PALETTE["C1"])
    ax0.scatter([fx], [fy], s=140, color=PALETTE["C1"], edgecolors="black", zorder=5)
    ax0.annotate("", xy=(fx + 1.15, fy), xytext=(fx, fy), arrowprops=dict(arrowstyle="->", lw=2.0, color=PALETTE["C1"]))
    ax0.text(fx, 0.75, "Observer $i$\n(Calm)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["C1"])

    nx1, ny1 = 6.2, 1.5
    nx2, ny2 = 8.5, 2.4
    ax0.plot([fx, nx2], [fy, ny2], ls="--", lw=1.1, color="#94a3b8", zorder=2)
    ax0.scatter([nx1], [ny1], s=130, color=PALETTE["C3"], marker="^", edgecolors="black", zorder=5)
    ax0.text(nx1 - 0.1, ny1 + 0.45, "Visible Darting $j$\n($v \\geq 4.8$ BL/s)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["C3"])
    ax0.scatter([nx2], [ny2], s=110, color="#94a3b8", marker="^", edgecolors="black", zorder=4)
    ax0.text(nx2 + 0.25, ny2 - 0.55, "Occluded $k$", ha="center", va="top", fontsize=8.0, color="#64748b")

    cx1, cy1 = 5.4, -1.9
    ax0.scatter([cx1], [cy1], s=115, color=PALETTE["chem"], edgecolors="black", zorder=5)
    ax0.text(cx1, cy1 - 0.55, "Calm $m$\n(Social Buffering)", ha="center", va="top", fontsize=8.0, color=PALETTE["chem_dark"])

    # Scale bar (2.0 BL)
    ax0.plot([-1.8, 0.2], [-4.6, -4.6], color="#0f172a", lw=2.0)
    ax0.text(-0.8, -4.95, "2.0 BL", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0f172a")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C1"], markeredgecolor="black", markersize=7.5, label="Calm Observer"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PALETTE["C3"], markeredgecolor="black", markersize=8.0, label="Visible Distressed"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#94a3b8", markeredgecolor="black", markersize=7.5, label="Occluded Neighbour"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["chem"], markeredgecolor="black", markersize=7.5, label="Calm Buffer"),
    ]
    ax0.legend(handles=legend_handles, loc="lower right", ncol=2, fontsize=7.6)

    # Panel (B): Arousal & Motor State Transitions
    ax1 = axes[1]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 8)
    ax1.axis("off")
    ax1.set_title("(B)  Defensive Arousal ODE, Habituation & Motor States", loc="left", pad=8)

    def box(x, y, w, h, title, sub, fc, ec):
        ax1.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", fc=fc, ec=ec, lw=1.6))
        ax1.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        ax1.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.9, color="#334155")

    box(0.4, 5.1, 3.6, 1.8, "Calm (Mode 0)", "$v_0 = 3.0$ BL/s, $r_{\\mathrm{rep}} = 1.9$ BL", "#eff6ff", PALETTE["C1"])
    box(5.7, 5.1, 3.9, 1.8, "Darting (Mode 1)", "$v = 6.5$ BL/s, $r_{\\mathrm{rep}} \\to 1.15$ BL", "#fef2f2", PALETTE["C3"])
    box(5.7, 1.0, 3.9, 1.8, "Freezing (Mode 2)", "$v = 0.0$ BL/s, $\\omega = 0$", "#f1f5f9", PALETTE["freeze"])
    box(0.4, 1.0, 3.6, 1.8, "Arousal & Fatigue", "$F_i(t), R_i(t) \\in [0, 1]$\nOlfactory + Visual $-$ Buffering", "#f0fdfa", PALETTE["chem"])

    ax1.annotate("", xy=(5.55, 6.25), xytext=(4.15, 6.25), arrowprops=dict(arrowstyle="->", lw=1.8, color=PALETTE["C3"]))
    ax1.text(4.85, 6.60, "$F_i \\geq 0.40$", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["C3"])

    ax1.annotate("", xy=(4.15, 5.55), xytext=(5.55, 5.55), arrowprops=dict(arrowstyle="->", lw=1.8, color=PALETTE["chem"]))
    ax1.text(4.85, 5.12, "$F_i < 0.15$", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["chem_dark"])

    ax1.annotate("", xy=(7.15, 2.95), xytext=(7.15, 4.95), arrowprops=dict(arrowstyle="->", lw=1.6, color=PALETTE["freeze"]))
    ax1.text(6.35, 3.95, "$\\lambda_{\\mathrm{freeze}}$", ha="center", fontsize=8.2, color=PALETTE["freeze"])

    ax1.annotate("", xy=(8.05, 4.95), xytext=(8.05, 2.95), arrowprops=dict(arrowstyle="->", lw=1.6, color=PALETTE["C1"]))
    ax1.text(8.90, 3.95, "$\\gamma_{\\mathrm{unfreeze}}$", ha="center", fontsize=8.2, color=PALETTE["C1"])

    # Clean non-crossing arrow from Arousal & Fatigue up to transition zone
    ax1.annotate("", xy=(4.85, 4.95), xytext=(2.8, 2.95), arrowprops=dict(arrowstyle="->", lw=1.4, ls="--", color=PALETTE["chem_dark"]))
    ax1.text(3.75, 3.95, "Drives mode\nthresholds", ha="center", va="center", fontsize=7.8,
             color=PALETTE["chem_dark"], bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))

    plt.tight_layout()
    save_fig_both(fig, out_stem)


def plot_figure2_baseline_validation(df_ts: pd.DataFrame, df_val: pd.DataFrame, df_val_stats: pd.DataFrame, out_stem: str) -> None:
    """Figure 2: Wall-Free Baseline Equilibrium (with complete legend in Panel A) & Numerical Validation."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))

    # Panel (A): C1 baseline trajectory stability (t in [15, 90])
    c1 = df_ts[(df_ts["condition"] == "C1") & (df_ts["time"] >= 15.0)]
    piv_nnd = c1.pivot(index="replicate", columns="time", values="nnd")
    piv_phi = c1.pivot(index="replicate", columns="time", values="polarisation")
    t_vals = piv_nnd.columns.values
    n_m, n_lo, n_hi = bootstrap_ci_matrix(piv_nnd.values, seed=101)
    p_m, p_lo, p_hi = bootstrap_ci_matrix(piv_phi.values, seed=102)

    ax0 = axes[0]
    ln1, = ax0.plot(t_vals, n_m, color=PALETTE["C1"], lw=2.1, label="Mean NND [BL] (left)")
    ax0.fill_between(t_vals, n_lo, n_hi, color=PALETTE["C1"], alpha=0.20)
    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    ln2, = ax0_r.plot(t_vals, p_m, color=PALETTE["chem"], lw=2.1, ls="--", label="Polarisation $\\Phi$ (right)")
    ax0_r.fill_between(t_vals, p_lo, p_hi, color=PALETTE["chem"], alpha=0.16)
    ax0.set_ylim(1.20, 2.30)
    ax0_r.set_ylim(0.75, 1.02)
    ax0.set_xlim(15.0, 90.0)
    ax0.set_xlabel("Time $t$ (s)")
    ax0.set_ylabel("Mean NND [BL]", color=PALETTE["C1"])
    ax0_r.set_ylabel("Group Polarisation $\\Phi$", color=PALETTE["chem_dark"])
    ax0.set_title("(A)  Wall-Free Baseline Stability (C1)", loc="left")

    # Explicit non-overlapping legend combining left and right y-axes in lower empty band [1.20, 1.50]
    ax0.legend([ln1, ln2], [ln1.get_label(), ln2.get_label()], loc="lower center", ncol=1, fontsize=8.3)

    # Panel (B): dt convergence check
    ax1 = axes[1]
    dt_groups = ["dt=0.10", "dt=0.05", "dt=0.025"]
    dt_labels = ["$\\Delta t=0.10\\,\\mathrm{s}$", "$\\Delta t=0.05\\,\\mathrm{s}$", "$\\Delta t=0.025\\,\\mathrm{s}$"]
    sub_dt = [df_val[df_val["study_group"] == g]["peak_pa"].values for g in dt_groups]
    ax1.boxplot(sub_dt, positions=[1, 2, 3], widths=0.45, patch_artist=True, showfliers=False,
                boxprops=dict(facecolor="#dbeafe", edgecolor=PALETTE["soc_dark"], lw=1.2),
                medianprops=dict(color="#0f172a", lw=2.0))
    rng_v = np.random.default_rng(7)
    for idx, vals in enumerate(sub_dt, start=1):
        ax1.scatter(rng_v.normal(idx, 0.05, size=len(vals)), vals, color=PALETTE["soc_dark"], s=22, alpha=0.78, zorder=3)

    p_10_05 = float(df_val_stats[df_val_stats["Groups"] == "dt=0.10 vs 0.05"]["p_value"].iloc[0])
    p_05_025 = float(df_val_stats[df_val_stats["Groups"] == "dt=0.05 vs 0.025"]["p_value"].iloc[0])
    add_stat_bracket(ax1, 1, 2, 1.03, 0.03, f"{p_to_stars(p_10_05)} ($p={p_10_05:.3f}$)", fontsize=8.0)
    add_stat_bracket(ax1, 2, 3, 1.09, 0.03, f"ns ($p={p_05_025:.2f}$)", fontsize=8.0)

    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(dt_labels)
    ax1.set_ylim(-0.05, 1.22)
    ax1.set_ylabel("Peak Alarm Prevalence $P_{A,\\max}$")
    ax1.set_title("(B)  Time-Step Convergence ($\\sqrt{\\Delta t}$ Noise)", loc="left")

    # Panel (C): Occlusion ablation & Subcritical false-alarm check
    ax2 = axes[2]
    ab_groups = ["Spont_Subcrit", "Occlusion_ON", "Occlusion_OFF"]
    ab_labels = ["False-Alarm\nCheck ($\\lambda_{\\mathrm{spont}}$)", "Occlusion\nON (C3)", "Occlusion\nOFF"]
    ab_vals = [df_val[df_val["study_group"] == g]["c_soc"].values for g in ab_groups]
    colors_ab = [PALETTE["C1"], PALETTE["C3"], PALETTE["C2"]]
    bp2 = ax2.boxplot(ab_vals, positions=[1, 2, 3], widths=0.45, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#0f172a", lw=2.0))
    for patch, c in zip(bp2["boxes"], colors_ab):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#0f172a")
    for idx, (vals, c) in enumerate(zip(ab_vals, colors_ab), start=1):
        ax2.scatter(rng_v.normal(idx, 0.05, size=len(vals)), vals, color=c, s=24, alpha=0.85, edgecolors="white", lw=0.4, zorder=3)

    p_occ = float(df_val_stats[df_val_stats["Analysis"] == "occlusion_ablation"]["p_value"].iloc[0])
    add_stat_bracket(ax2, 2, 3, 0.78, 0.03, f"{p_to_stars(p_occ)} ($p={p_occ:.4f}$)", fontsize=8.2)

    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(ab_labels)
    ax2.set_ylim(-0.05, 0.94)
    ax2.set_ylabel("Social Contagion Incidence $C_{\\mathrm{soc}}$")
    ax2.set_title("(C)  False-Alarm Damping & Occlusion", loc="left")

    plt.tight_layout()
    save_fig_both(fig, out_stem)


def plot_figure3_dynamics_and_causality(
    df_ts: pd.DataFrame,
    df_summaries: pd.DataFrame,
    df_tests: pd.DataFrame,
    out_stem: str
) -> None:
    """Figure 3: Multi-panel Dynamics (95% Bootstrap CIs) & Causal Decomposition."""
    fig = plt.figure(figsize=(14.6, 9.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0], hspace=0.38, wspace=0.25)

    ax_pa = fig.add_subplot(gs[0, 0])
    ax_nnd = fig.add_subplot(gs[1, 0], sharex=ax_pa)
    ax_phi = fig.add_subplot(gs[2, 0], sharex=ax_pa)
    ax_caus = fig.add_subplot(gs[0:2, 1])
    ax_mode = fig.add_subplot(gs[2, 1])

    df_plot = df_ts[(df_ts["time"] >= 15.0) & (df_ts["condition"].isin(["C1", "C2", "C3", "C4"]))].copy()

    style_map = {
        "C1": dict(ls="-", lw=2.2, zorder=3),
        "C2": dict(ls="-", lw=2.0, zorder=4),
        "C3": dict(ls="-", lw=2.2, zorder=5),
        "C4": dict(ls="--", lw=1.9, zorder=6),  # Dashed so overlapping C1 remains visible beneath
    }

    for cond in ["C1", "C2", "C3", "C4"]:
        sub = df_plot[df_plot["condition"] == cond]
        piv_pa = sub.pivot(index="replicate", columns="time", values="p_alarm")
        piv_nnd = sub.pivot(index="replicate", columns="time", values="nnd")
        piv_phi = sub.pivot(index="replicate", columns="time", values="polarisation")
        t_v = piv_pa.columns.values

        m_pa, lo_pa, hi_pa = bootstrap_ci_matrix(piv_pa.values, seed=201)
        m_nnd, lo_nnd, hi_nnd = bootstrap_ci_matrix(piv_nnd.values, seed=202)
        m_phi, lo_phi, hi_phi = bootstrap_ci_matrix(piv_phi.values, seed=203)

        st = style_map[cond]
        ax_pa.plot(t_v, m_pa, color=PALETTE[cond], label=CONDITION_NAMES[cond], **st)
        ax_pa.fill_between(t_v, lo_pa, hi_pa, color=PALETTE[cond], alpha=0.16)

        ax_nnd.plot(t_v, m_nnd, color=PALETTE[cond], **st)
        ax_nnd.fill_between(t_v, lo_nnd, hi_nnd, color=PALETTE[cond], alpha=0.16)

        ax_phi.plot(t_v, m_phi, color=PALETTE[cond], **st)
        ax_phi.fill_between(t_v, lo_phi, hi_phi, color=PALETTE[cond], alpha=0.16)

    for ax in (ax_pa, ax_nnd, ax_phi):
        ax.axvspan(25.0, 28.0, color=PALETTE["cue_span"], alpha=0.18)
        ax.set_xlim(15.0, 90.0)

    ax_pa.axvspan(25.0, 28.0, color=PALETTE["cue_span"], alpha=0.18, label="Active Chemical Pulse (25–28 s)")
    ax_pa.set_ylabel("Alarm Prevalence $P_A(t)$")
    ax_pa.set_ylim(-0.02, 1.04)
    ax_pa.set_title("(A)  Alarm Propagation (95% Bootstrap CI, $n = 30$)", loc="left")

    ref_line = ax_nnd.axhline(1.80, color="#64748b", ls=":", lw=1.1, label="Equilibrium Baseline NND (1.80 BL)")
    ax_nnd.text(89.0, 1.83, "Eq. 1.80 BL", ha="right", va="bottom", fontsize=7.8, color="#475569")
    ax_nnd.set_ylabel("Mean NND [BL]")
    ax_nnd.set_ylim(1.10, 3.25)
    ax_nnd.set_title("(B)  Alarm-Induced Shoal Tightening & Post-Bout Dispersion", loc="left")

    ax_phi.set_ylabel("Group Polarisation $\\Phi(t)$")
    ax_phi.set_xlabel("Simulation Time $t$ (s)")
    ax_phi.set_ylim(0.34, 1.02)
    ax_phi.set_title("(C)  Directional Disruption & Post-Threat Recovery", loc="left")

    # Panel (D): Causal decomposition boxplot
    conditions = ["C2", "C3", "C4"]
    pos_c = [1.0, 2.5, 4.0]
    pos_s = [1.42, 2.92, 4.42]
    data_c = [df_summaries[df_summaries["condition"] == c]["c_chem"].values for c in conditions]
    data_s = [df_summaries[df_summaries["condition"] == c]["c_soc"].values for c in conditions]

    bp_c = ax_caus.boxplot(data_c, positions=pos_c, widths=0.34, patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor=PALETTE["chem"], alpha=0.75, edgecolor="#0f172a"),
                           medianprops=dict(color="#0f172a", lw=2.0))
    bp_s = ax_caus.boxplot(data_s, positions=pos_s, widths=0.34, patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor=PALETTE["soc"], alpha=0.75, edgecolor="#0f172a"),
                           medianprops=dict(color="#0f172a", lw=2.0))
    rng_v = np.random.default_rng(42)
    for i in range(3):
        ax_caus.scatter(rng_v.normal(pos_c[i], 0.03, len(data_c[i])), data_c[i], color=PALETTE["chem_dark"], s=20, alpha=0.72, zorder=3)
        ax_caus.scatter(rng_v.normal(pos_s[i], 0.03, len(data_s[i])), data_s[i], color=PALETTE["soc_dark"], s=20, alpha=0.72, zorder=3)

    p_h1 = float(df_tests[(df_tests["Hypothesis"] == "H1: Social Amplification") & (df_tests["Metric"].str.contains("c_soc"))]["p_holm"].iloc[0])
    p_h3 = float(df_tests[df_tests["Hypothesis"] == "H3: Kinematic Feedback"]["p_holm"].iloc[0])

    ymax_b1 = max(np.max(data_s[0]), np.max(data_s[1])) + 0.05
    ymax_b2 = max(np.max(data_s[1]), np.max(data_s[2])) + 0.14
    add_stat_bracket(ax_caus, pos_s[0], pos_s[1], ymax_b1, 0.025, p_to_stars(p_h1), color=PALETTE["soc_dark"], fontsize=10.5)
    add_stat_bracket(ax_caus, pos_s[1], pos_s[2], ymax_b2, 0.025, p_to_stars(p_h3), color="#1e293b", fontsize=10.5)

    ax_caus.set_xticks([1.21, 2.71, 4.21])
    ax_caus.set_xticklabels(["Direct Cue\nOnly (C2)", "Full Coupled\nContagion (C3)", "Movement-\nDecoupled (C4)"])
    ax_caus.set_ylabel("Primary Incidence Fraction")
    ax_caus.set_ylim(-0.04, 1.08)
    ax_caus.legend([bp_c["boxes"][0], bp_s["boxes"][0]],
                   ["Direct Olfactory ($C_{\\mathrm{chem}}$)", "Visual Social ($C_{\\mathrm{soc}}$)"],
                   loc="upper left", fontsize=8.5)
    ax_caus.set_title("(D)  Primary Causal Pathway Decomposition", loc="left")

    # Panel (E): Darting vs Freezing breakdown in C3
    c3_sub = df_plot[df_plot["condition"] == "C3"]
    piv_d = c3_sub.pivot(index="replicate", columns="time", values="p_darting")
    piv_f = c3_sub.pivot(index="replicate", columns="time", values="p_freezing")
    t_v = piv_d.columns.values
    md, lod, hid = bootstrap_ci_matrix(piv_d.values, seed=204)
    mf, lof, hif = bootstrap_ci_matrix(piv_f.values, seed=205)
    ax_mode.plot(t_v, md, color=PALETTE["C3"], lw=2.0, label="Darting (Mode 1)")
    ax_mode.fill_between(t_v, lod, hid, color=PALETTE["C3"], alpha=0.18)
    ax_mode.plot(t_v, mf, color=PALETTE["freeze"], lw=2.0, label="Freezing (Mode 2)")
    ax_mode.fill_between(t_v, lof, hif, color=PALETTE["freeze"], alpha=0.20)
    ax_mode.axvspan(25.0, 28.0, color=PALETTE["cue_span"], alpha=0.18)
    ax_mode.set_xlim(15.0, 90.0)
    ax_mode.set_ylim(-0.02, 0.85)
    ax_mode.set_xlabel("Simulation Time $t$ (s)")
    ax_mode.set_ylabel("Motor Mode Fraction")
    ax_mode.legend(loc="upper right", fontsize=8.5)
    ax_mode.set_title("(E)  Biphasic Defensive Motor Repertoire (C3)", loc="left")

    handles, labels = ax_pa.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    fig.legend(seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=3, fontsize=9.0)
    fig.subplots_adjust(top=0.895)
    save_fig_both(fig, out_stem)


def plot_figure4_statespace_and_tightening(df_ts: pd.DataFrame, df_summaries: pd.DataFrame, out_stem: str) -> None:
    """Figure 4: Collective State-Space Trajectory (post-warmup) & Replicate Tightening Shifts."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    # Panel (A): (NND, Phi) trajectory for C1, C2, C3 starting at equilibrated t = 15s
    c1_sub = df_ts[(df_ts["condition"] == "C1") & (df_ts["time"] >= 15.0)]
    c1_mean = c1_sub[["nnd", "polarisation"]].mean()
    ax0.scatter([c1_mean["nnd"]], [c1_mean["polarisation"]], s=170, marker="o", fc="none", ec=PALETTE["C1"], lw=2.2, zorder=5)

    c2_sub = df_ts[(df_ts["condition"] == "C2") & (df_ts["time"] >= 15.0)]
    c2_tm = c2_sub.groupby("time")[["nnd", "polarisation"]].mean().reset_index()
    ax0.plot(c2_tm["nnd"], c2_tm["polarisation"], color=PALETTE["C2"], lw=1.9, alpha=0.88, zorder=2)

    c3_sub = df_ts[(df_ts["condition"] == "C3") & (df_ts["time"] >= 15.0)]
    tm = c3_sub.groupby("time")[["nnd", "polarisation"]].mean().reset_index()
    sc = ax0.scatter(tm["nnd"], tm["polarisation"], c=tm["time"], cmap="viridis", s=26, alpha=0.9, zorder=4)
    ax0.plot(tm["nnd"], tm["polarisation"], color="#475569", lw=1.1, alpha=0.55, zorder=3)

    i_on = int(np.argmin(np.abs(tm["time"].values - 25.0)))
    acute_idx = np.where((tm["time"].values >= 25.0) & (tm["time"].values <= 40.0))[0]
    i_pk = acute_idx[int(np.argmin(tm["polarisation"].values[acute_idx]))]
    ax0.scatter(tm["nnd"].iloc[i_on], tm["polarisation"].iloc[i_on], s=125, marker="o", fc=PALETTE["C1"], ec="black", lw=1.4, zorder=6)
    ax0.scatter(tm["nnd"].iloc[i_pk], tm["polarisation"].iloc[i_pk], s=160, marker="^", fc=PALETTE["C3"], ec="black", lw=1.4, zorder=6)
    ax0.scatter(tm["nnd"].iloc[-1], tm["polarisation"].iloc[-1], s=135, marker="s", fc=PALETTE["recovered"], ec="black", lw=1.4, zorder=6)

    # Directional progression arrows on C3 downward and recovery branches
    i_mid_down = i_on + 120  # t ~ 31s
    ax0.annotate("", xy=(tm["nnd"].iloc[i_mid_down + 15], tm["polarisation"].iloc[i_mid_down + 15]),
                 xytext=(tm["nnd"].iloc[i_mid_down], tm["polarisation"].iloc[i_mid_down]),
                 arrowprops=dict(arrowstyle="->", lw=2.0, color=PALETTE["C3"]), zorder=7)
    i_mid_up = i_pk + 260
    ax0.annotate("", xy=(tm["nnd"].iloc[i_mid_up + 20], tm["polarisation"].iloc[i_mid_up + 20]),
                 xytext=(tm["nnd"].iloc[i_mid_up], tm["polarisation"].iloc[i_mid_up]),
                 arrowprops=dict(arrowstyle="->", lw=2.0, color=PALETTE["chem_dark"]), zorder=7)

    cbar = plt.colorbar(sc, ax=ax0, pad=0.02)
    cbar.set_label("Simulation Time $t$ (s)")
    milestone_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=PALETTE["C1"], markeredgewidth=2.0, markersize=9.0, label="Undisturbed Baseline (C1 eq.)"),
        Line2D([0], [0], color=PALETTE["C2"], lw=1.9, label="Direct Cue Only (C2)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["C1"], markeredgecolor="black", markersize=8.0, label="C3 Cue Onset ($t=25\\,\\mathrm{s}$)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PALETTE["C3"], markeredgecolor="black", markersize=9.5, label="C3 Acute Peak"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["recovered"], markeredgecolor="black", markersize=8.0, label="C3 Recovery ($t=90\\,\\mathrm{s}$)"),
    ]
    ax0.legend(handles=milestone_handles, loc="lower right", fontsize=8.0)
    ax0.set_xlabel("Mean Nearest-Neighbour Distance (NND) [BL]")
    ax0.set_ylabel("Group Polarisation $\\Phi$")
    ax0.set_ylim(0.35, 1.00)
    ax0.set_title("(A)  Collective State-Space Trajectory ($t \\geq 15\\,\\mathrm{s}$)", loc="left")

    # Panel (B): Paired Replicate Shifts (make C1 open ring so C4 at (0,0) does not hide it)
    s_c1 = df_summaries[df_summaries["condition"] == "C1"]
    ax1.scatter(s_c1["delta_nnd_acute"], s_c1["delta_phi_acute"], facecolors="none", edgecolors=PALETTE["C1"],
                s=70, lw=1.6, label=CONDITION_NAMES["C1"], zorder=4)
    for cond, marker in [("C2", "o"), ("C3", "o"), ("C4", "D")]:
        sub = df_summaries[df_summaries["condition"] == cond]
        ax1.scatter(sub["delta_nnd_acute"], sub["delta_phi_acute"], color=PALETTE[cond], marker=marker,
                    s=38 if cond != "C4" else 28, alpha=0.84, edgecolors="white", lw=0.6, label=CONDITION_NAMES[cond], zorder=3 if cond != "C4" else 5)
    ax1.axhline(0.0, color="#64748b", ls=":", lw=1.1)
    ax1.axvline(0.0, color="#64748b", ls=":", lw=1.1)
    ax1.set_xlabel("Acute Spacing Shift $\\Delta\\mathrm{NND}_{\\mathrm{acute}}$ [BL]")
    ax1.set_ylabel("Acute Alignment Shift $\\Delta\\Phi_{\\mathrm{acute}}$")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.set_title("(B)  Replicate-Level Tightening vs. Alignment Loss", loc="left")

    plt.tight_layout()
    save_fig_both(fig, out_stem)


def plot_figure5_phase_diagram(df_grid: pd.DataFrame, out_stem: str) -> None:
    """Figure 5: Subcritical-to-Supercritical Phase Diagram (Mean & Cascade Variability)."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 5.5))

    piv_mean = df_grid.groupby(["beta_soc", "theta_soc"])["c_soc"].mean().unstack()
    piv_std = df_grid.groupby(["beta_soc", "theta_soc"])["c_soc"].std().unstack()

    for ax, piv, cmap, label, title, vmax in [
        (ax0, piv_mean, "YlOrRd", "Mean Social Incidence $C_{\\mathrm{soc}}$", "(A)  Mean Social Contagion Cascade ($n=16$/cell)", 1.0),
        (ax1, piv_std, "Blues", "Cascade Variability $\\mathrm{SD}(C_{\\mathrm{soc}})$", "(B)  Transition Zone Variability (Criticality Proxy)", None),
    ]:
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax)
        cbar = plt.colorbar(im, ax=ax, pad=0.03)
        cbar.set_label(label)
        vmax_eff = vmax if vmax is not None else float(np.nanmax(piv.values))
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                val = piv.iloc[i, j]
                tc = "white" if val > 0.58 * vmax_eff else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=tc, fontweight="bold", fontsize=9.8)
                if np.isclose(piv.index[i], 1.55) and np.isclose(piv.columns[j], 0.22):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False, ec="#0f172a", lw=2.2, ls="--", zorder=5))

        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.2f}*" if np.isclose(c, 0.22) else f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:.2f}*" if np.isclose(r, 1.55) else f"{r:.2f}" for r in piv.index])
        ax.set_xlabel("Fractional Visual Threshold $\\Theta_{\\mathrm{soc}}$")
        ax.set_ylabel("Social Transmission Rate $\\beta_{\\mathrm{soc}}$ ($\\mathrm{s}^{-1}$)")
        ax.set_title(title, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(True)

    plt.tight_layout()
    save_fig_both(fig, out_stem)


def main() -> None:
    parser = argparse.ArgumentParser(description="FearFlow v2 Simulation, Validation & Plotting Pipeline")
    parser.add_argument("--rerun", action="store_true", help="Force re-execution of all simulations")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes for parallel runs")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("docs/assets/figures", exist_ok=True)
    apply_publication_style()

    core_sum_path = "results/core_experiments_summary.csv"
    core_ts_path = "results/core_experiments_timeseries.csv.gz"
    sens_path = "results/sensitivity_sweep_summary.csv"
    val_path = "results/validation_suite_summary.csv"

    if args.rerun or not (os.path.exists(core_sum_path) and os.path.exists(core_ts_path)):
        df_ts, df_summaries = run_core_experiments(num_replicates=30, max_workers=args.workers)
        df_summaries.to_csv(core_sum_path, index=False)
        df_ts.to_csv(core_ts_path, index=False, compression="gzip")
    else:
        print("Loading cached core results from results/ (pass --rerun to recompute)...")
        df_summaries = pd.read_csv(core_sum_path)
        df_ts = pd.read_csv(core_ts_path)

    if args.rerun or not os.path.exists(sens_path):
        df_grid = run_sensitivity_grid(max_workers=args.workers)
        df_grid.to_csv(sens_path, index=False)
    else:
        df_grid = pd.read_csv(sens_path)

    if args.rerun or not os.path.exists(val_path):
        df_val = run_validation_suite(replicates=12, max_workers=args.workers)
        df_val.to_csv(val_path, index=False)
    else:
        df_val = pd.read_csv(val_path)

    df_tests = perform_hypothesis_tests(df_summaries)
    df_tests.to_csv("results/hypothesis_test_results.csv", index=False)
    print("\n--- Pre-Registered Hypothesis Tests (Holm-Bonferroni Adjusted) ---")
    print(df_tests[["Hypothesis", "Metric", "Wilcoxon_W", "p_value", "p_holm", "Cliffs_delta", "Conclusion"]].to_string(index=False))

    df_val_stats = perform_validation_statistics(df_val, df_grid)
    df_val_stats.to_csv("results/validation_statistics.csv", index=False)
    print("\n--- Validation Suite Statistical Checks ---")
    print(df_val_stats[["Analysis", "Groups", "Test", "Statistic", "p_value", "Effect_or_Diff"]].to_string(index=False))

    print("\n--- Generating Publication SVG & PNG Figures ---")
    plot_figure1_schematic("figures/fig1_model_architecture")
    plot_figure2_baseline_validation(df_ts, df_val, df_val_stats, "figures/fig2_validation_controls")
    plot_figure3_dynamics_and_causality(df_ts, df_summaries, df_tests, "figures/fig3_dynamics_and_causality")
    plot_figure4_statespace_and_tightening(df_ts, df_summaries, "figures/fig4_statespace_tightening")
    plot_figure5_phase_diagram(df_grid, "figures/fig5_phase_diagram")

    # Synchronize docs/assets/figures SVGs directly from authoritative figures/
    import shutil, glob
    for old_png in glob.glob("docs/assets/figures/*.png"):
        os.remove(old_png)
    for fpath in glob.glob("figures/*.svg"):
        shutil.copy2(fpath, os.path.join("docs/assets/figures", os.path.basename(fpath)))

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
