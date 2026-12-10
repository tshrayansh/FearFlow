"""
Configuration module for the FearFlow Zebrafish Alarm Contagion ABM (v2).

Defines discrete motor modes, physical/ethological parameters, Couzin zonal
interaction settings, visual occlusion geometry, arousal/habituation/buffering
kinetics, and experimental condition presets.
"""

from dataclasses import dataclass
from typing import Any


# Observable Motor Modes
MODE_CALM = 0       # Baseline shoaling / cruising
MODE_DARTING = 1    # Acute erratic high-speed antipredator darting
MODE_FREEZING = 2   # Defensive immobility / freezing bout

# Primary Onset Origin Tags (mutually exclusive first-trigger accounting)
ORIGIN_NONE = 0     # Never crossed alarm onset threshold
ORIGIN_CHEM = 1     # First triggered primarily by direct olfactory cue
ORIGIN_SOC = 2      # First triggered primarily by visual social contagion
ORIGIN_SPONT = 3    # First triggered by spontaneous background startle


@dataclass
class SimulationConfig:
    """Complete parameter configuration for the 2D zebrafish alarm ABM."""

    # Arena & Simulation Timing
    num_agents: int = 50                  # Shoal size N
    arena_size: float = 120.0             # Arena side length L (BL, used if boundary_mode="walled")
    boundary_mode: str = "open"           # "open" (unbounded Couzin space) or "walled"
    wall_margin: float = 5.0              # Soft wall margin (BL, if boundary_mode="walled")
    wall_weight: float = 2.5              # Wall repulsion vector weight
    dt: float = 0.05                      # Integration time step (s, 20 Hz)
    t_total: float = 90.0                 # Total simulation duration (s)
    t_warmup: float = 25.0                # Equilibration warmup before cue onset (s)
    t_cue_end: float = 28.0               # End of active chemical release (s, 3s acute flank pulse)
    tau_cue_decay: float = 1.2            # Post-pulse chemical plume dissipation time constant (s)

    # Initial Shoal Placement
    init_disk_radius: float = 6.5         # Initial shoal disk radius (BL)
    init_center_x: float = 25.0           # Initial centroid X (BL)
    init_center_y: float = 60.0           # Initial centroid Y (BL)
    init_heading_sd: float = 0.30         # Initial heading spread around +x (rad)

    # Visual Perception & Occlusion (Strandburg-Peshkin et al., 2013; Couzin et al., 2002)
    blind_angle: float = 1.0471975512     # Posterior blind cone phi_blind = 60 deg (pi/3 rad)
    body_width: float = 0.25              # Fish body width for 2D angular occlusion (BL)
    use_occlusion: bool = True            # Enable 2D line-of-sight angular occlusion

    # Metric Interaction Zones (BL)
    r_repulsion_calm: float = 1.9         # Calm personal-space zone (yields NND0 ~ 1.6-1.9 BL)
    r_repulsion_alarm: float = 1.15       # Compressed personal-space zone under alarm (shoal tightening)
    r_hard_core: float = 0.65             # Hard-core collision avoidance radius (BL)
    r_orientation: float = 5.0            # Zone of orientation outer radius (BL)
    r_attraction: float = 12.0            # Zone of attraction outer radius (BL)
    w_repulsion: float = 4.5              # Smooth repulsion weight inside r_repulsion

    # Calm / Baseline Kinematics (Mode 0)
    v_calm: float = 3.0                   # Cruising speed (BL/s; Miller & Gerlai, 2012)
    w_orient_calm: float = 0.9            # Alignment weight (yields natural Phi0 ~ 0.85-0.91)
    w_attract_calm: float = 0.50          # Cohesion weight
    noise_sd_calm: float = 0.42           # Angular diffusion scale (rad / sqrt(s))
    omega_max_calm: float = 5.0           # Max steering turn rate (rad/s)

    # Darting Kinematics (Mode 1)
    v_dart: float = 6.5                   # Erratic burst speed (BL/s; ~2.2x cruise)
    w_orient_dart: float = 0.35           # Reduced directional consensus during erratic darting
    w_attract_dart: float = 1.6           # Elevated shoal attraction under threat (Speedie & Gerlai, 2008)
    noise_sd_dart: float = 1.5            # Erratic zig-zag angular diffusion (rad / sqrt(s))
    omega_max_dart: float = 14.0          # High-agility escape turning rate (rad/s)

    # Freezing Kinematics (Mode 2)
    v_freeze: float = 0.0                 # Immobility during freezing (BL/s; Kalueff et al., 2013)
    lambda_freeze: float = 0.06           # Transition rate Darting -> Freezing while aroused (s^-1)
    gamma_unfreeze: float = 0.25          # Transition rate Freezing -> Darting/Calm (s^-1, mean ~4s bout)

    # Chemical Plume Subsystem (Mathuru et al., 2012)
    cue_sigma: float = 2.5                # Spatial Gaussian plume SD (BL)
    cue_offset_forward: float = 1.5       # Cue anchor offset ahead of shoal centroid at t_warmup (BL)
    cue_offset_lateral: float = 3.6       # Cue anchor lateral offset for ~22-28% flank hit (BL)
    cue_min_conc: float = 0.15            # Normalized concentration threshold for olfactory detection
    alpha_chem: float = 4.0               # Direct olfactory arousal drive rate (s^-1)

    # Observable-Kinematic Visual Contagion, Habituation & Buffering
    # (Rosenthal et al., 2015; Faustino et al., 2017; Poel et al., 2022; Akinrinade et al., 2023)
    r_soc: float = 5.5                    # Visual social contagion sensing radius (BL)
    theta_soc: float = 0.22               # Fractional threshold of visibly distressed neighbours
    beta_soc: float = 1.55                # Social arousal drive rate (s^-1)
    v_obs_dart_thresh: float = 4.8        # Observable speed threshold indicating darting (BL/s)
    omega_obs_dart_thresh: float = 7.5    # Observable turn-rate threshold (> omega_max_calm=5.0)
    v_obs_freeze_thresh: float = 0.5      # Observable speed threshold indicating freezing (BL/s)
    lambda_spont: float = 0.0             # Spontaneous background false-startle rate (s^-1)

    # Arousal Thresholds, Habituation & Social Buffering
    theta_onset: float = 0.40             # Arousal F_i crossing into acute defensive mode
    theta_calm: float = 0.15              # Lower hysteresis bound returning to MODE_CALM
    gamma_decay: float = 0.22             # Intrinsic arousal decay rate (s^-1)
    gamma_buffer: float = 0.28            # Social buffering decay boost from calm neighbours (s^-1)
    eta_refractory: float = 0.40          # Sensory habituation buildup rate during alarm (s^-1)
    kappa_refractory: float = 0.05        # Refractory recovery rate while calm (s^-1)

    # Experimental Control Toggles
    decoupled_kinematics: bool = False    # If True (C4), agents keep calm movement while emitting visual alarm
    telepathic_mode: bool = False         # Legacy diagnostic flag; kept False so contagion uses observables


def get_condition_config(condition_name: str, **overrides: Any) -> SimulationConfig:
    """
    Factory creating SimulationConfig for the four core experimental conditions:
      C1: Undisturbed Baseline (no chemical cue, no social contagion)
      C2: Direct Chemical Cue Only (olfactory cue active, beta_soc = 0; oxtr-/- analogue)
      C3: Full Coupled Contagion (olfactory + observable-kinematic visual contagion + full motion)
      C4: Movement-Decoupled Control (olfactory + visual signalling active, movement kept calm)
    """
    cfg = SimulationConfig()

    if condition_name == "C1":
        cfg.alpha_chem = 0.0
        cfg.beta_soc = 0.0
        cfg.decoupled_kinematics = False
    elif condition_name == "C2":
        cfg.alpha_chem = 4.0
        cfg.beta_soc = 0.0
        cfg.decoupled_kinematics = False
    elif condition_name == "C3":
        cfg.alpha_chem = 4.0
        cfg.beta_soc = 1.55
        cfg.decoupled_kinematics = False
    elif condition_name == "C4":
        cfg.alpha_chem = 4.0
        cfg.beta_soc = 1.55
        cfg.decoupled_kinematics = True
    else:
        raise ValueError(f"Unknown condition_name: {condition_name!r}. Expected 'C1', 'C2', 'C3', or 'C4'.")

    for key, value in overrides.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            raise AttributeError(f"Unknown configuration parameter: {key}")

    return cfg
