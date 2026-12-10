"""
FearFlow: Zebrafish Alarm Contagion Agent-Based Model (ABM) Package (v2).
Decoupling direct olfactory alarm sensing from observable-kinematic visual
fear contagion and social buffering in shoaling Danio rerio.
"""

from .config import (
    SimulationConfig,
    get_condition_config,
    MODE_CALM,
    MODE_DARTING,
    MODE_FREEZING,
    ORIGIN_NONE,
    ORIGIN_CHEM,
    ORIGIN_SOC,
    ORIGIN_SPONT
)
from .kinematics import (
    wrap_to_pi,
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
    summarize_replicate,
    bootstrap_ci_matrix
)
from .simulator import run_replicate

__all__ = [
    "SimulationConfig",
    "get_condition_config",
    "MODE_CALM",
    "MODE_DARTING",
    "MODE_FREEZING",
    "ORIGIN_NONE",
    "ORIGIN_CHEM",
    "ORIGIN_SOC",
    "ORIGIN_SPONT",
    "wrap_to_pi",
    "compute_pairwise_geometry",
    "compute_couzin_vectors",
    "compute_wall_avoidance",
    "update_kinematics",
    "compute_chemical_drive",
    "compute_observable_distress",
    "compute_social_drive_and_buffering",
    "update_arousal_and_modes",
    "compute_frame_metrics",
    "summarize_replicate",
    "bootstrap_ci_matrix",
    "run_replicate",
]
