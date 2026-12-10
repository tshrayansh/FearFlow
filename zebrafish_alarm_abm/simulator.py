"""
Simulator module for FearFlow (v2).

Executes single stochastic replicates with:
  - Paired Common-Random-Number (CRN) warm-up synchronization across conditions
  - Smooth Gaussian chemical plume anchored offset ahead of shoal at t_warmup
  - Occlusion-aware Couzin kinematics and observable-kinematic visual contagion
  - Sensory habituation, social buffering, and spatio-temporal onset tracking
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional

from .config import (
    SimulationConfig,
    MODE_CALM,
    ORIGIN_NONE
)
from .kinematics import (
    compute_pairwise_geometry,
    compute_couzin_vectors,
    compute_wall_avoidance,
    update_kinematics
)
from .contagion import (
    compute_chemical_drive,
    compute_observable_distress,
    compute_social_drive_and_buffering,
    update_arousal_and_modes
)
from .metrics import (
    compute_frame_metrics,
    summarize_replicate
)


def run_replicate(
    cfg: SimulationConfig,
    seed: int,
    condition_id: str = "C3"
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[np.ndarray]]:
    """Executes a single simulation replicate of duration cfg.t_total."""
    rng = np.random.default_rng(seed)
    num_agents = cfg.num_agents
    num_steps = int(round(cfg.t_total / cfg.dt))
    warmup_step = int(round(cfg.t_warmup / cfg.dt))
    max_vis_range = max(cfg.r_attraction, cfg.r_soc)

    # 1. Initialization
    r_rand = cfg.init_disk_radius * np.sqrt(rng.uniform(0.0, 1.0, size=num_agents))
    theta_rand = rng.uniform(0.0, 2.0 * np.pi, size=num_agents)
    positions = np.zeros((num_agents, 2), dtype=np.float64)
    positions[:, 0] = cfg.init_center_x + r_rand * np.cos(theta_rand)
    positions[:, 1] = cfg.init_center_y + r_rand * np.sin(theta_rand)

    headings = rng.normal(0.0, cfg.init_heading_sd, size=num_agents)
    speeds = np.full(num_agents, cfg.v_calm, dtype=np.float64)
    turn_rates = np.zeros(num_agents, dtype=np.float64)

    arousal = np.zeros(num_agents, dtype=np.float64)
    refractory = np.zeros(num_agents, dtype=np.float64)
    modes = np.full(num_agents, MODE_CALM, dtype=np.int32)
    origins = np.full(num_agents, ORIGIN_NONE, dtype=np.int32)
    trigger_times = np.full(num_agents, np.nan, dtype=np.float64)

    cue_center: Optional[np.ndarray] = None
    pos_at_warmup: Optional[np.ndarray] = None
    step_records = []

    # 2. Main Simulation Loop
    for step in range(num_steps):
        current_time = step * cfg.dt

        if step == warmup_step:
            centroid = np.mean(positions, axis=0)
            heading_vecs = np.column_stack([np.cos(headings), np.sin(headings)])
            group_v = np.sum(heading_vecs, axis=0)
            group_speed = np.linalg.norm(group_v)
            v_unit = (group_v / group_speed) if group_speed > 1e-6 else np.array([1.0, 0.0])
            v_perp = np.array([-v_unit[1], v_unit[0]])

            if cfg.alpha_chem > 0.0:
                raw_cue = (
                    centroid
                    + (cfg.cue_offset_forward * v_unit)
                    + (cfg.cue_offset_lateral * v_perp)
                )
                if cfg.boundary_mode == "walled":
                    safe_margin = cfg.cue_sigma * 1.5 + 1.0
                    cue_center = np.clip(raw_cue, safe_margin, cfg.arena_size - safe_margin)
                else:
                    cue_center = raw_cue
                pos_at_warmup = positions.copy()

        dist, unit_r, _, visible_mask = compute_pairwise_geometry(
            positions=positions,
            headings=headings,
            blind_angle=cfg.blind_angle,
            body_width=cfg.body_width,
            use_occlusion=cfg.use_occlusion,
            max_vis_range=max_vis_range
        )

        if current_time >= cfg.t_warmup:
            chem_drive = compute_chemical_drive(positions, cue_center, current_time, cfg)
            visibly_distressed = compute_observable_distress(speeds, turn_rates, modes, cfg)
            soc_drive, f_calm = compute_social_drive_and_buffering(
                dist=dist,
                visible_mask=visible_mask,
                visibly_distressed=visibly_distressed,
                modes=modes,
                cfg=cfg
            )
            arousal, refractory, modes, origins, trigger_times = update_arousal_and_modes(
                arousal=arousal,
                refractory=refractory,
                modes=modes,
                origins=origins,
                trigger_times=trigger_times,
                chem_drive=chem_drive,
                soc_drive=soc_drive,
                f_calm=f_calm,
                cfg=cfg,
                current_time=current_time,
                rng=rng
            )

        social_vecs = compute_couzin_vectors(
            dist=dist,
            unit_r=unit_r,
            headings=headings,
            visible_mask=visible_mask,
            modes=modes,
            arousal=arousal,
            cfg=cfg
        )
        wall_vecs = (
            compute_wall_avoidance(positions, cfg.arena_size, cfg.wall_margin)
            if cfg.boundary_mode == "walled"
            else np.zeros_like(positions)
        )
        positions, headings, speeds, turn_rates = update_kinematics(
            positions=positions,
            headings=headings,
            social_vecs=social_vecs,
            wall_vecs=wall_vecs,
            modes=modes,
            cfg=cfg,
            rng=rng
        )

        frame_dict = compute_frame_metrics(
            positions=positions,
            headings=headings,
            speeds=speeds,
            modes=modes,
            arousal=arousal,
            r_cluster_threshold=cfg.r_attraction,
            pairwise_dists=dist
        )
        frame_dict["time"] = current_time
        frame_dict["step"] = step
        frame_dict["condition"] = condition_id
        frame_dict["seed"] = seed
        step_records.append(frame_dict)

    df_metrics = pd.DataFrame(step_records)
    dist_to_chem_seed: Optional[np.ndarray] = None
    if pos_at_warmup is not None:
        chem_mask = (origins == 1)  # ORIGIN_CHEM
        if np.any(chem_mask):
            chem_centroid = np.mean(pos_at_warmup[chem_mask], axis=0)
            dist_to_chem_seed = np.linalg.norm(pos_at_warmup - chem_centroid, axis=1)
        elif cue_center is not None:
            dist_to_chem_seed = np.linalg.norm(pos_at_warmup - cue_center, axis=1)

    summary = summarize_replicate(
        df=df_metrics,
        origins=origins,
        trigger_times=trigger_times,
        dist_to_cue_at_onset=dist_to_chem_seed,
        num_agents=num_agents,
        t_warmup=cfg.t_warmup
    )
    summary["condition"] = condition_id
    summary["seed"] = seed

    return df_metrics, summary, cue_center
