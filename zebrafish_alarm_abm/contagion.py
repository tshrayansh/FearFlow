"""
Contagion, Habituation, and Defensive Arousal module for FearFlow (v2).

Implements:
  - Continuous-concentration Gaussian chemical plume with smooth temporal decay
  - Observable-kinematic visual distress detection (zero telepathy in C3)
  - Occlusion-aware fractional social hazard (Rosenthal et al., 2015)
  - Social buffering from visibly calm neighbours (Faustino et al., 2017)
  - Continuous arousal + sensory habituation ODE (preventing unbiological runaway loops)
  - Hysteretic motor mode transitions (Calm / Darting / Freezing)
  - Mutually exclusive primary-cause accounting (Chem vs. Soc vs. Spont)
"""

import numpy as np
from typing import Tuple, Optional
from .config import (
    SimulationConfig,
    MODE_CALM,
    MODE_DARTING,
    MODE_FREEZING,
    ORIGIN_NONE,
    ORIGIN_CHEM,
    ORIGIN_SOC,
    ORIGIN_SPONT
)


def compute_chemical_drive(
    positions: np.ndarray,
    cue_center: Optional[np.ndarray],
    current_time: float,
    cfg: SimulationConfig
) -> np.ndarray:
    """Computes direct olfactory arousal drive rate lambda_chem_i for each agent."""
    num_agents = positions.shape[0]
    hazard = np.zeros(num_agents, dtype=np.float64)

    if cue_center is None or cfg.alpha_chem <= 0.0 or current_time < cfg.t_warmup:
        return hazard

    if current_time <= cfg.t_cue_end:
        temporal_gain = 1.0
    else:
        dt_after = current_time - cfg.t_cue_end
        if cfg.tau_cue_decay <= 0.0 or dt_after > 6.0 * cfg.tau_cue_decay:
            return hazard
        temporal_gain = np.exp(-dt_after / cfg.tau_cue_decay)

    dist_sq = np.sum((positions - cue_center) ** 2, axis=1)
    conc = temporal_gain * np.exp(-dist_sq / (2.0 * cfg.cue_sigma ** 2))
    eff_conc = np.maximum(0.0, conc - cfg.cue_min_conc) / np.maximum(1.0 - cfg.cue_min_conc, 1e-9)
    hazard = cfg.alpha_chem * eff_conc
    return hazard


def compute_observable_distress(
    speeds: np.ndarray,
    turn_rates: np.ndarray,
    modes: np.ndarray,
    cfg: SimulationConfig
) -> np.ndarray:
    """
    Determines whether each agent appears visibly distressed to neighbours.
    Biological conditions infer distress STRICTLY from observable kinematics;
    Condition C4 (decoupled_kinematics=True) emits a movement-decoupled visual flag.
    """
    if cfg.telepathic_mode or cfg.decoupled_kinematics:
        return modes != MODE_CALM

    return (
        (speeds >= cfg.v_obs_dart_thresh)
        | (turn_rates >= cfg.omega_obs_dart_thresh)
        | (speeds <= cfg.v_obs_freeze_thresh)
    )


def compute_social_drive_and_buffering(
    dist: np.ndarray,
    visible_mask: np.ndarray,
    visibly_distressed: np.ndarray,
    modes: np.ndarray,
    cfg: SimulationConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes occlusion-filtered fractional social hazard and calm buffering fraction."""
    num_agents = dist.shape[0]
    soc_mask = (dist <= cfg.r_soc) & visible_mask
    np.fill_diagonal(soc_mask, False)

    num_vis = np.count_nonzero(soc_mask, axis=1).astype(np.float64)
    has_vis = num_vis > 0.0

    num_distressed = soc_mask.astype(np.float64) @ visibly_distressed.astype(np.float64)
    f_distressed = np.where(has_vis, num_distressed / np.maximum(num_vis, 1.0), 0.0)

    if cfg.beta_soc > 0.0:
        soc_hazard = cfg.beta_soc * np.maximum(0.0, f_distressed - cfg.theta_soc)
    else:
        soc_hazard = np.zeros(num_agents, dtype=np.float64)

    if cfg.telepathic_mode or cfg.decoupled_kinematics:
        is_calm_vis = (modes == MODE_CALM).astype(np.float64)
    else:
        is_calm_vis = (~visibly_distressed).astype(np.float64)

    num_calm = soc_mask.astype(np.float64) @ is_calm_vis
    f_calm = np.where(has_vis, num_calm / np.maximum(num_vis, 1.0), 0.0)

    return soc_hazard, f_calm


def update_arousal_and_modes(
    arousal: np.ndarray,
    refractory: np.ndarray,
    modes: np.ndarray,
    origins: np.ndarray,
    trigger_times: np.ndarray,
    chem_drive: np.ndarray,
    soc_drive: np.ndarray,
    f_calm: np.ndarray,
    cfg: SimulationConfig,
    current_time: float,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Advances continuous defensive arousal F_i(t), sensory habituation/refractory
    state R_i(t), and discrete motor modes (Calm, Darting, Freezing) over dt.
    """
    num_agents = arousal.shape[0]
    dt = cfg.dt

    # 1. Optional spontaneous startle impulse (subcriticality stress testing)
    spont_hit = np.zeros(num_agents, dtype=bool)
    u_spont = rng.uniform(0.0, 1.0, size=num_agents)
    if cfg.lambda_spont > 0.0:
        p_spont = 1.0 - np.exp(-cfg.lambda_spont * dt)
        spont_hit = u_spont < p_spont

    # 2. Habituation / refractory attenuation (prevents perpetual self-excitation)
    eff_drive = (chem_drive + soc_drive) * np.maximum(0.0, 1.0 - refractory)
    total_decay = cfg.gamma_decay + (cfg.gamma_buffer * f_calm)
    rate_sum = eff_drive + total_decay

    new_arousal = np.where(
        rate_sum > 1e-12,
        (eff_drive / rate_sum) + (arousal - (eff_drive / rate_sum)) * np.exp(-rate_sum * dt),
        arousal
    )
    new_arousal = np.where(spont_hit, np.maximum(new_arousal, 0.65), new_arousal)
    new_arousal = np.clip(new_arousal, 0.0, 1.0)

    # Update sensory refractory fatigue R_i in [0, 1]
    is_alarmed = (modes != MODE_CALM)
    new_refractory = np.where(
        is_alarmed,
        1.0 - (1.0 - refractory) * np.exp(-cfg.eta_refractory * dt),
        refractory * np.exp(-cfg.kappa_refractory * dt)
    )

    # 3. Hysteretic motor mode transitions
    new_modes = modes.copy()
    u_mode = rng.uniform(0.0, 1.0, size=num_agents)

    calm_to_dart = (modes == MODE_CALM) & (new_arousal >= cfg.theta_onset)
    new_modes[calm_to_dart] = MODE_DARTING

    if cfg.lambda_freeze > 0.0:
        p_freeze = 1.0 - np.exp(-cfg.lambda_freeze * dt)
        dart_to_freeze = (modes == MODE_DARTING) & (new_arousal >= cfg.theta_onset) & (u_mode < p_freeze)
        new_modes[dart_to_freeze] = MODE_FREEZING

    p_unfreeze = 1.0 - np.exp(-cfg.gamma_unfreeze * dt)
    unfreeze = (modes == MODE_FREEZING) & (u_mode < p_unfreeze)
    new_modes[unfreeze & (new_arousal >= cfg.theta_calm)] = MODE_DARTING
    new_modes[unfreeze & (new_arousal < cfg.theta_calm)] = MODE_CALM

    dart_to_calm = (modes == MODE_DARTING) & (new_arousal < cfg.theta_calm)
    new_modes[dart_to_calm] = MODE_CALM

    # 4. Mutually exclusive primary onset causal attribution
    new_origins = origins.copy()
    new_triggers = trigger_times.copy()
    first_onset = (origins == ORIGIN_NONE) & (new_modes != MODE_CALM)

    if np.any(first_onset):
        total_raw_drive = chem_drive + soc_drive
        spont_only = first_onset & spont_hit & (total_raw_drive <= 1e-12)
        chem_dom = first_onset & (~spont_only) & (chem_drive >= soc_drive) & (chem_drive > 0.0)
        soc_dom = first_onset & (~spont_only) & (~chem_dom) & (soc_drive > 0.0)
        fallback_spont = first_onset & (~spont_only) & (~chem_dom) & (~soc_dom)

        new_origins[chem_dom] = ORIGIN_CHEM
        new_origins[soc_dom] = ORIGIN_SOC
        new_origins[spont_only | fallback_spont] = ORIGIN_SPONT
        new_triggers[first_onset] = current_time

    return new_arousal, new_refractory, new_modes, new_origins, new_triggers
