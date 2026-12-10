"""
Metrics module for FearFlow (v2).

Computes frame-level macroscopic collective/epidemiological metrics (reusing
precomputed pairwise distance matrices for speed) and independent replicate-level
summary statistics, including spatio-temporal wave propagation diagnostics and
percentile bootstrap confidence intervals.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from .config import (
    MODE_CALM,
    MODE_DARTING,
    MODE_FREEZING,
    ORIGIN_CHEM,
    ORIGIN_SOC,
    ORIGIN_SPONT
)


def compute_frame_metrics(
    positions: np.ndarray,
    headings: np.ndarray,
    speeds: np.ndarray,
    modes: np.ndarray,
    arousal: np.ndarray,
    r_cluster_threshold: float = 12.0,
    pairwise_dists: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Calculates macroscopic collective and behavioural state metrics for one step."""
    num_agents = positions.shape[0]

    n_calm = int(np.count_nonzero(modes == MODE_CALM))
    n_dart = int(np.count_nonzero(modes == MODE_DARTING))
    n_freeze = int(np.count_nonzero(modes == MODE_FREEZING))
    n_alarm = n_dart + n_freeze

    p_alarm = n_alarm / float(num_agents)
    p_dart = n_dart / float(num_agents)
    p_freeze = n_freeze / float(num_agents)

    if pairwise_dists is None:
        dists = squareform(pdist(positions))
    else:
        dists = pairwise_dists.copy()

    np.fill_diagonal(dists, np.inf)
    mean_nnd = float(np.mean(np.min(dists, axis=1)))

    np.fill_diagonal(dists, 0.0)
    mean_iid = float(np.sum(dists) / float(num_agents * max(num_agents - 1, 1)))

    heading_vecs = np.column_stack([np.cos(headings), np.sin(headings)])
    polarisation = float(np.linalg.norm(np.sum(heading_vecs, axis=0) / float(num_agents)))

    adj_bool = dists <= r_cluster_threshold
    # Fast BFS check for single connected component (avoids scipy sparse overhead in common case)
    visited = adj_bool[0].copy()
    while True:
        nxt = np.any(adj_bool[visited], axis=0) | visited
        if np.array_equal(nxt, visited):
            break
        visited = nxt
    if np.all(visited):
        n_clusters = 1
    else:
        n_clusters, _ = connected_components(adj_bool.astype(int), directed=False)

    return {
        "n_calm": n_calm,
        "n_darting": n_dart,
        "n_freezing": n_freeze,
        "p_alarm": p_alarm,
        "p_darting": p_dart,
        "p_freezing": p_freeze,
        "mean_arousal": float(np.mean(arousal)),
        "mean_speed": float(np.mean(speeds)),
        "nnd": mean_nnd,
        "iid": mean_iid,
        "polarisation": polarisation,
        "n_clusters": int(n_clusters),
    }


def summarize_replicate(
    df: pd.DataFrame,
    origins: np.ndarray,
    trigger_times: np.ndarray,
    dist_to_cue_at_onset: Optional[np.ndarray],
    num_agents: int,
    t_warmup: float = 25.0
) -> Dict[str, Any]:
    """
    Computes replicate-level scalar summary statistics over equilibrated baseline,
    acute response, and recovery windows, plus wave propagation diagnostics.
    """
    baseline_mask = (df["time"] >= max(0.0, t_warmup - 10.0)) & (df["time"] < t_warmup)
    if not baseline_mask.any():
        baseline_mask = df["time"] < t_warmup
        if not baseline_mask.any():
            baseline_mask = pd.Series(True, index=df.index)

    acute_mask = (df["time"] >= t_warmup) & (df["time"] <= t_warmup + 15.0)
    if not acute_mask.any():
        acute_mask = df["time"] >= t_warmup

    t_max = float(df["time"].max())
    recov_mask = df["time"] >= max(t_warmup, t_max - 15.0)
    post_mask = df["time"] >= t_warmup
    if not post_mask.any():
        post_mask = pd.Series(True, index=df.index)

    baseline_nnd = float(df.loc[baseline_mask, "nnd"].mean())
    baseline_iid = float(df.loc[baseline_mask, "iid"].mean())
    baseline_phi = float(df.loc[baseline_mask, "polarisation"].mean())
    baseline_speed = float(df.loc[baseline_mask, "mean_speed"].mean())

    acute_nnd = float(df.loc[acute_mask, "nnd"].mean())
    acute_iid = float(df.loc[acute_mask, "iid"].mean())
    acute_phi = float(df.loc[acute_mask, "polarisation"].mean())
    acute_speed = float(df.loc[acute_mask, "mean_speed"].mean())

    recov_nnd = float(df.loc[recov_mask, "nnd"].mean())
    recov_phi = float(df.loc[recov_mask, "polarisation"].mean())

    peak_pa = float(df.loc[post_mask, "p_alarm"].max())
    peak_darting = float(df.loc[post_mask, "p_darting"].max())
    peak_freezing = float(df.loc[post_mask, "p_freezing"].max())
    min_nnd = float(df.loc[post_mask, "nnd"].min())
    min_phi = float(df.loc[post_mask, "polarisation"].min())
    max_clusters = int(df.loc[post_mask, "n_clusters"].max())

    c_chem = float(np.count_nonzero(origins == ORIGIN_CHEM)) / float(num_agents)
    c_soc = float(np.count_nonzero(origins == ORIGIN_SOC)) / float(num_agents)
    c_spont = float(np.count_nonzero(origins == ORIGIN_SPONT)) / float(num_agents)
    c_total = c_chem + c_soc + c_spont

    if df.loc[post_mask, "p_alarm"].max() > 0:
        idx_peak = df.loc[post_mask, "p_alarm"].idxmax()
        t_peak = float(df.loc[idx_peak, "time"])
    else:
        t_peak = np.nan

    chem_times = trigger_times[origins == ORIGIN_CHEM]
    soc_times = trigger_times[origins == ORIGIN_SOC]
    mean_onset_chem = float(np.nanmean(chem_times)) if len(chem_times) > 0 else np.nan
    mean_onset_soc = float(np.nanmean(soc_times)) if len(soc_times) > 0 else np.nan
    soc_lag = (
        float(mean_onset_soc - mean_onset_chem)
        if (not np.isnan(mean_onset_chem) and not np.isnan(mean_onset_soc))
        else np.nan
    )

    wave_dist_corr = np.nan
    if dist_to_cue_at_onset is not None:
        soc_idx = (origins == ORIGIN_SOC) & (~np.isnan(trigger_times))
        if np.count_nonzero(soc_idx) >= 4:
            d_sub = dist_to_cue_at_onset[soc_idx]
            t_sub = trigger_times[soc_idx]
            if np.std(d_sub) > 1e-9 and np.std(t_sub) > 1e-9:
                wave_dist_corr = float(np.corrcoef(d_sub, t_sub)[0, 1])

    return {
        "baseline_nnd": baseline_nnd,
        "baseline_iid": baseline_iid,
        "baseline_phi": baseline_phi,
        "baseline_speed": baseline_speed,
        "acute_nnd": acute_nnd,
        "acute_iid": acute_iid,
        "acute_phi": acute_phi,
        "acute_speed": acute_speed,
        "recov_nnd": recov_nnd,
        "recov_phi": recov_phi,
        "peak_pa": peak_pa,
        "peak_darting": peak_darting,
        "peak_freezing": peak_freezing,
        "min_nnd": min_nnd,
        "min_phi": min_phi,
        "max_clusters": max_clusters,
        "c_chem": c_chem,
        "c_soc": c_soc,
        "c_spont": c_spont,
        "c_total": c_total,
        "t_peak": t_peak,
        "mean_onset_chem": mean_onset_chem,
        "mean_onset_soc": mean_onset_soc,
        "soc_lag": soc_lag,
        "wave_dist_corr": wave_dist_corr,
        "delta_nnd_acute": acute_nnd - baseline_nnd,
        "delta_iid_acute": acute_iid - baseline_iid,
        "delta_phi_acute": acute_phi - baseline_phi,
        "delta_nnd_min": min_nnd - baseline_nnd,
        "delta_phi_min": min_phi - baseline_phi,
    }


def bootstrap_ci_matrix(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 12345
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes ensemble mean and percentile bootstrap confidence intervals along axis 0
    for a (n_replicates, n_timepoints) matrix.
    """
    rng = np.random.default_rng(seed)
    n_rep = values.shape[0]
    mean = np.mean(values, axis=0)
    if n_rep < 2:
        return mean, mean.copy(), mean.copy()

    idx = rng.integers(0, n_rep, size=(n_boot, n_rep))
    boot_means = np.mean(values[idx], axis=1)
    lo = np.percentile(boot_means, 100.0 * (alpha / 2.0), axis=0)
    hi = np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return mean, lo, hi
