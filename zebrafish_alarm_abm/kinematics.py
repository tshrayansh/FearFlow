"""
Kinematics and Visual Sensory Network module for FearFlow (v2).

Implements:
  - Fast vectorized 2D pairwise geometry, bearing angles, and anterior visual FOV
  - 2D line-of-sight angular occlusion (Strandburg-Peshkin et al., 2013)
  - Smooth state-dependent Couzin zonal forces with personal-space compression
  - Open-domain or soft-walled boundary handling with zero-vector heading safety
  - Dimensionally consistent sqrt(dt)-scaled angular diffusion and kinematic observables
"""

import numpy as np
from typing import Tuple
from .config import SimulationConfig, MODE_CALM, MODE_DARTING, MODE_FREEZING


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wraps angles in radians to the interval [-pi, pi)."""
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def compute_pairwise_geometry(
    positions: np.ndarray,
    headings: np.ndarray,
    blind_angle: float,
    body_width: float = 0.25,
    use_occlusion: bool = True,
    max_vis_range: float = 12.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes pairwise displacement vectors, distances, FOV mask, and 2D
    line-of-sight occlusion-aware visual perception mask.
    """
    num_agents = positions.shape[0]
    dr = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    dist = np.hypot(dr[:, :, 0], dr[:, :, 1])

    safe_dist = np.maximum(dist, 1e-9)[:, :, np.newaxis]
    unit_r = dr / safe_dist

    # Anterior FOV check via dot product v_i . r_ij >= cos(pi - phi_blind / 2)
    heading_vecs = np.column_stack([np.cos(headings), np.sin(headings)])
    cos_bearing = np.einsum("ik,ijk->ij", heading_vecs, unit_r)
    cos_fov_thresh = np.cos(np.pi - (blind_angle / 2.0))
    in_fov = (cos_bearing >= cos_fov_thresh) & (dist <= max_vis_range)
    np.fill_diagonal(in_fov, False)

    if not use_occlusion or num_agents <= 2:
        return dist, unit_r, in_fov, in_fov.copy()

    # Cosine of angular half-width subtended by fish k at distance d_ik
    cos_half_ang = 1.0 / np.sqrt(1.0 + (0.5 * body_width / np.maximum(dist, 0.25)) ** 2)

    if num_agents <= 80:
        # Vectorized 2D angular occlusion using unit-vector dot products (zero trig overhead)
        cos_sep = np.einsum("ijk,ilk->ijl", unit_r, unit_r)
        is_closer = dist[:, np.newaxis, :] < dist[:, :, np.newaxis]
        occluded_by_k = is_closer & in_fov[:, np.newaxis, :] & (cos_sep >= cos_half_ang[:, np.newaxis, :])
        occluded = np.any(occluded_by_k, axis=2)
    else:
        abs_angle = np.arctan2(dr[:, :, 1], dr[:, :, 0])
        rel_bearing = wrap_to_pi(abs_angle - headings[:, np.newaxis])
        half_ang = np.arctan2(0.5 * body_width, np.maximum(dist, 0.25))
        two_pi = 2.0 * np.pi
        occluded = np.zeros((num_agents, num_agents), dtype=bool)
        for i in range(num_agents):
            fov_idx = np.flatnonzero(in_fov[i])
            if len(fov_idx) <= 1:
                continue
            d_sub = dist[i, fov_idx]
            b_sub = rel_bearing[i, fov_idx]
            hw_sub = half_ang[i, fov_idx]
            is_closer = d_sub[np.newaxis, :] < d_sub[:, np.newaxis]
            raw_sep = np.abs(b_sub[:, np.newaxis] - b_sub[np.newaxis, :])
            ang_sep = np.minimum(raw_sep, two_pi - raw_sep)
            occ_sub = np.any(is_closer & (ang_sep <= hw_sub[np.newaxis, :]), axis=1)
            occluded[i, fov_idx] = occ_sub

    visible_mask = in_fov & (~occluded)
    return dist, unit_r, in_fov, visible_mask


def compute_couzin_vectors(
    dist: np.ndarray,
    unit_r: np.ndarray,
    headings: np.ndarray,
    visible_mask: np.ndarray,
    modes: np.ndarray,
    arousal: np.ndarray,
    cfg: SimulationConfig
) -> np.ndarray:
    """
    Computes vectorized social steering vectors combining smooth personal-space
    repulsion with occlusion-aware orientation and attraction.
    """
    num_agents = dist.shape[0]
    heading_vecs = np.column_stack([np.cos(headings), np.sin(headings)])

    if cfg.decoupled_kinematics:
        eff_dart = np.zeros(num_agents, dtype=bool)
        eff_arousal = np.zeros(num_agents, dtype=np.float64)
    else:
        eff_dart = (modes == MODE_DARTING)
        eff_arousal = arousal

    # State-dependent personal space radius (compresses smoothly with arousal)
    r_rep_i = cfg.r_repulsion_calm - eff_arousal * (cfg.r_repulsion_calm - cfg.r_repulsion_alarm)
    r_rep_mat = r_rep_i[:, np.newaxis]

    rep_mask = (dist <= r_rep_mat)
    np.fill_diagonal(rep_mask, False)
    hard_mask = (dist <= cfg.r_hard_core)
    np.fill_diagonal(hard_mask, False)

    rep_strength = np.where(
        rep_mask,
        np.maximum(0.0, (r_rep_mat - dist) / np.maximum(r_rep_mat - cfg.r_hard_core, 0.25)) + 0.25,
        0.0
    )
    f_rep = -np.sum(rep_strength[:, :, np.newaxis] * unit_r, axis=1)

    ori_mask = (dist > r_rep_mat) & (dist <= cfg.r_orientation) & visible_mask
    att_mask = (dist > r_rep_mat) & (dist <= cfg.r_attraction) & visible_mask

    ori_counts = np.count_nonzero(ori_mask, axis=1)
    sum_ori = ori_mask.astype(np.float64) @ heading_vecs
    norm_ori = np.linalg.norm(sum_ori, axis=1, keepdims=True)
    u_ori = np.where(norm_ori > 1e-9, sum_ori / np.maximum(norm_ori, 1e-9), 0.0)

    att_counts = np.count_nonzero(att_mask, axis=1)
    sum_att = np.sum(att_mask[:, :, np.newaxis] * unit_r, axis=1)
    norm_att = np.linalg.norm(sum_att, axis=1, keepdims=True)
    u_att = np.where(norm_att > 1e-9, sum_att / np.maximum(norm_att, 1e-9), 0.0)

    w_o = np.where(eff_dart, cfg.w_orient_dart, cfg.w_orient_calm)[:, np.newaxis]
    w_a = np.where(eff_dart, cfg.w_attract_dart, cfg.w_attract_calm)[:, np.newaxis]

    social_align_att = (w_o * u_ori) + (w_a * u_att)
    has_hard_rep = np.any(hard_mask, axis=1)[:, np.newaxis]
    has_any_social = (ori_counts > 0) | (att_counts > 0) | np.any(rep_mask, axis=1)

    desired = np.where(
        has_hard_rep,
        f_rep,
        (cfg.w_repulsion * f_rep) + social_align_att
    )
    desired = np.where(has_any_social[:, np.newaxis], desired, heading_vecs)
    return desired


def compute_wall_avoidance(
    positions: np.ndarray,
    arena_size: float,
    wall_margin: float
) -> np.ndarray:
    """Computes soft inward wall repulsion vectors when boundary_mode == 'walled'."""
    wall_vecs = np.zeros_like(positions)
    x = positions[:, 0]
    y = positions[:, 1]

    mask_left = x < wall_margin
    wall_vecs[mask_left, 0] += (wall_margin - x[mask_left]) / wall_margin

    mask_right = x > (arena_size - wall_margin)
    wall_vecs[mask_right, 0] -= (x[mask_right] - (arena_size - wall_margin)) / wall_margin

    mask_bottom = y < wall_margin
    wall_vecs[mask_bottom, 1] += (wall_margin - y[mask_bottom]) / wall_margin

    mask_top = y > (arena_size - wall_margin)
    wall_vecs[mask_top, 1] -= (y[mask_top] - (arena_size - wall_margin)) / wall_margin

    return wall_vecs


def update_kinematics(
    positions: np.ndarray,
    headings: np.ndarray,
    social_vecs: np.ndarray,
    wall_vecs: np.ndarray,
    modes: np.ndarray,
    cfg: SimulationConfig,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Updates headings and positions using zero-vector safe target angles,
    turn-rate clamped social steering + sqrt(dt)-scaled angular diffusion,
    and freezing immobility.
    """
    num_agents = positions.shape[0]

    social_norm = np.linalg.norm(social_vecs, axis=-1, keepdims=True)
    u_soc = np.where(social_norm > 1e-9, social_vecs / np.maximum(social_norm, 1e-9), 0.0)

    if cfg.boundary_mode == "walled":
        combined_vecs = u_soc + (cfg.wall_weight * wall_vecs)
    else:
        combined_vecs = u_soc

    comb_norm = np.linalg.norm(combined_vecs, axis=-1)
    valid_vec = comb_norm > 1e-9
    target_angles = np.where(
        valid_vec,
        np.arctan2(combined_vecs[:, 1], combined_vecs[:, 0]),
        headings
    )

    if cfg.decoupled_kinematics:
        is_dart = np.zeros(num_agents, dtype=bool)
        is_freeze = np.zeros(num_agents, dtype=bool)
    else:
        is_dart = (modes == MODE_DARTING)
        is_freeze = (modes == MODE_FREEZING)

    noise_scale = np.where(is_dart, cfg.noise_sd_dart, cfg.noise_sd_calm)
    omega_max = np.where(is_dart, cfg.omega_max_dart, cfg.omega_max_calm)
    speeds = np.where(is_freeze, cfg.v_freeze, np.where(is_dart, cfg.v_dart, cfg.v_calm))

    steer_diff = wrap_to_pi(target_angles - headings)
    max_turn_step = omega_max * cfg.dt
    clamped_steer = np.clip(steer_diff, -max_turn_step, max_turn_step)

    wiener_noise = rng.normal(loc=0.0, scale=noise_scale * np.sqrt(cfg.dt), size=num_agents)
    total_turn = np.where(is_freeze, 0.0, np.clip(clamped_steer + wiener_noise, -max_turn_step, max_turn_step))

    new_headings = wrap_to_pi(headings + total_turn)
    turn_rates = np.abs(total_turn) / cfg.dt

    step_vecs = np.column_stack([np.cos(new_headings), np.sin(new_headings)])
    new_positions = positions + (speeds[:, np.newaxis] * step_vecs * cfg.dt)

    if cfg.boundary_mode == "walled":
        new_positions[:, 0] = np.clip(new_positions[:, 0], 0.1, cfg.arena_size - 0.1)
        new_positions[:, 1] = np.clip(new_positions[:, 1], 0.1, cfg.arena_size - 0.1)

    return new_positions, new_headings, speeds, turn_rates
