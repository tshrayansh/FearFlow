"""
Comprehensive Unit & Integration Test Suite for FearFlow (v2).

Validates:
  1. Angle wrapping and zero-vector heading safety
  2. Visual FOV and 2D angular occlusion geometry
  3. Dimensionally consistent sqrt(dt) angular diffusion scaling
  4. Observable-kinematic distress detection (zero telepathy in biological mode)
  5. Gaussian chemical plume, social buffering, and habituation decay
  6. Condition preset factory and walled boundary handling
  7. CRN warm-up pairing, mutually exclusive causal origins, and dynamic p-value formatting
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import pytest

from zebrafish_alarm_abm.config import (
    SimulationConfig,
    get_condition_config,
    MODE_CALM,
    MODE_DARTING,
    MODE_FREEZING,
    ORIGIN_NONE,
    ORIGIN_CHEM,
    ORIGIN_SOC,
    ORIGIN_SPONT,
)
from zebrafish_alarm_abm.kinematics import (
    wrap_to_pi,
    compute_pairwise_geometry,
    compute_couzin_vectors,
    compute_wall_avoidance,
    update_kinematics,
)
from zebrafish_alarm_abm.contagion import (
    compute_chemical_drive,
    compute_observable_distress,
    compute_social_drive_and_buffering,
    update_arousal_and_modes,
)
from zebrafish_alarm_abm.metrics import bootstrap_ci_matrix
from zebrafish_alarm_abm.simulator import run_replicate
from zebrafish_alarm_abm.run_experiments import format_p_sig


def test_angle_wrapping():
    angles = np.array([0.0, np.pi, -np.pi, 3.0 * np.pi, -3.0 * np.pi, 2.0 * np.pi])
    wrapped = wrap_to_pi(angles)
    assert np.all(wrapped >= -np.pi)
    assert np.all(wrapped < np.pi)
    assert np.isclose(wrapped[0], 0.0)
    assert np.isclose(wrapped[3], -np.pi)


def test_visual_fov_and_2d_occlusion():
    """
    Agent 0 at (0, 0) heading East (0 rad).
    Agent 1 at (2, 0) directly ahead -> visible.
    Agent 2 at (4, 0) directly behind Agent 1 -> occluded when use_occlusion=True.
    Agent 3 at (-2, 0) in rear 60-deg blind cone -> not in FOV.
    Agent 4 at (3, 2) ahead-left -> visible.
    """
    positions = np.array([
        [0.0, 0.0],
        [2.0, 0.0],
        [4.0, 0.0],
        [-2.0, 0.0],
        [3.0, 2.0],
    ])
    headings = np.zeros(5)

    _, _, in_fov, vis_occ = compute_pairwise_geometry(
        positions, headings, blind_angle=np.pi / 3.0, body_width=0.25, use_occlusion=True
    )
    assert bool(in_fov[0, 1]) is True
    assert bool(in_fov[0, 2]) is True
    assert bool(in_fov[0, 3]) is False
    assert bool(vis_occ[0, 1]) is True
    assert bool(vis_occ[0, 2]) is False  # Occluded by Agent 1
    assert bool(vis_occ[0, 4]) is True

    _, _, _, vis_no_occ = compute_pairwise_geometry(
        positions, headings, blind_angle=np.pi / 3.0, body_width=0.25, use_occlusion=False
    )
    assert bool(vis_no_occ[0, 2]) is True


def test_zero_vector_heading_preservation():
    """Exact cancellation of symmetric repulsion must preserve heading, not snap East (0 rad)."""
    cfg = SimulationConfig(boundary_mode="open", noise_sd_calm=0.0)
    positions = np.array([[10.0, 10.0], [10.5, 10.0], [9.5, 10.0]])
    headings = np.array([np.pi / 2.0, np.pi / 2.0, np.pi / 2.0])
    modes = np.array([MODE_CALM, MODE_CALM, MODE_CALM])
    arousal = np.zeros(3)

    dist, unit_r, _, vis = compute_pairwise_geometry(positions, headings, cfg.blind_angle)
    social_vecs = compute_couzin_vectors(dist, unit_r, headings, vis, modes, arousal, cfg)
    wall_vecs = np.zeros_like(positions)
    _, new_headings, _, _ = update_kinematics(
        positions, headings, social_vecs, wall_vecs, modes, cfg, np.random.default_rng(1)
    )
    assert np.isclose(new_headings[0], np.pi / 2.0, atol=1e-6)


def test_sqrt_dt_noise_scaling():
    """Single-step angular noise variance must scale linearly with dt (SD ~ sqrt(dt))."""
    vars_by_dt = []
    for dt in (0.08, 0.02):
        cfg = SimulationConfig(
            num_agents=1, dt=dt, noise_sd_calm=0.4, omega_max_calm=50.0, boundary_mode="open"
        )
        rng = np.random.default_rng(99)
        turns = []
        for _ in range(1500):
            _, nh, _, _ = update_kinematics(
                np.array([[0.0, 0.0]]),
                np.array([0.0]),
                np.array([[1.0, 0.0]]),
                np.array([[0.0, 0.0]]),
                np.array([MODE_CALM]),
                cfg,
                rng,
            )
            turns.append(nh[0])
        vars_by_dt.append(np.var(turns))
    ratio = vars_by_dt[0] / vars_by_dt[1]
    assert 3.4 < ratio < 4.6  # Expected 0.08 / 0.02 = 4.0


def test_observable_kinematic_contagion_no_telepathy():
    """In biological C3 mode, internal mode alone without anomalous speed/turn must NOT signal distress."""
    cfg_bio = get_condition_config("C3")
    # Agent 0 has hidden MODE_DARTING, but swims calmly at 3.0 BL/s and 0 turn rate
    obs_fake = compute_observable_distress(
        speeds=np.array([3.0, 6.5, 0.0, 3.0]),
        turn_rates=np.array([0.0, 2.0, 0.0, 8.5]),
        modes=np.array([MODE_DARTING, MODE_CALM, MODE_CALM, MODE_CALM]),
        cfg=cfg_bio,
    )
    assert list(obs_fake) == [False, True, True, True]

    cfg_c4 = get_condition_config("C4")
    obs_c4 = compute_observable_distress(
        speeds=np.array([3.0, 3.0]),
        turn_rates=np.array([0.0, 0.0]),
        modes=np.array([MODE_DARTING, MODE_CALM]),
        cfg=cfg_c4,
    )
    assert list(obs_c4) == [True, False]


def test_social_buffering_and_chemical_decay():
    cfg = SimulationConfig(dt=0.05, t_warmup=20.0, t_cue_end=23.0, tau_cue_decay=1.0)
    positions = np.array([[0.0, 0.0], [10.0, 0.0]])
    cue_center = np.array([0.0, 0.0])

    h_active = compute_chemical_drive(positions, cue_center, 21.0, cfg)
    h_tail = compute_chemical_drive(positions, cue_center, 24.0, cfg)
    assert h_active[0] > h_tail[0] > 0.0
    assert h_active[1] == 0.0

    # Social buffering: f_calm = 1.0 decays arousal strictly faster than f_calm = 0.0
    rng = np.random.default_rng(7)
    a_unbuf, _, _, _, _ = update_arousal_and_modes(
        np.array([0.6]), np.array([0.0]), np.array([MODE_DARTING]), np.array([ORIGIN_CHEM]), np.array([20.0]),
        np.array([0.0]), np.array([0.0]), np.array([0.0]), cfg, 25.0, rng
    )
    a_buf, _, _, _, _ = update_arousal_and_modes(
        np.array([0.6]), np.array([0.0]), np.array([MODE_DARTING]), np.array([ORIGIN_CHEM]), np.array([20.0]),
        np.array([0.0]), np.array([0.0]), np.array([1.0]), cfg, 25.0, rng
    )
    assert a_buf[0] < a_unbuf[0] < 0.6


def test_condition_presets_and_walled_bounds():
    c1 = get_condition_config("C1")
    c2 = get_condition_config("C2")
    c3 = get_condition_config("C3")
    c4 = get_condition_config("C4")
    assert c1.alpha_chem == 0.0 and c1.beta_soc == 0.0
    assert c2.alpha_chem > 0.0 and c2.beta_soc == 0.0
    assert c3.beta_soc > 0.0 and c3.decoupled_kinematics is False
    assert c4.decoupled_kinematics is True

    with pytest.raises(ValueError):
        get_condition_config("INVALID")
    with pytest.raises(AttributeError):
        get_condition_config("C3", nonexistent_param=1.0)

    wall_v = compute_wall_avoidance(np.array([[1.0, 50.0], [119.0, 50.0]]), arena_size=120.0, wall_margin=5.0)
    assert wall_v[0, 0] > 0.0
    assert wall_v[1, 0] < 0.0


def test_crn_warmup_pairing_and_pipeline_invariants():
    cfg_c1 = get_condition_config("C1", num_agents=20, t_total=12.0, t_warmup=6.0, t_cue_end=8.0, dt=0.1)
    cfg_c3 = get_condition_config("C3", num_agents=20, t_total=12.0, t_warmup=6.0, t_cue_end=8.0, dt=0.1)

    df1, sum1, cue1 = run_replicate(cfg_c1, seed=1001, condition_id="C1")
    df3, sum3, cue3 = run_replicate(cfg_c3, seed=1001, condition_id="C3")

    assert cue1 is None and cue3 is not None
    assert sum1["peak_pa"] == 0.0
    assert 0.0 <= sum3["c_total"] <= 1.0
    assert np.isclose(sum3["c_total"], sum3["c_chem"] + sum3["c_soc"] + sum3["c_spont"])

    # Warm-up frames (t < 6.0 s) must match across C1 and C3 under paired CRN seed
    w1 = df1[df1["time"] < 6.0][["nnd", "polarisation"]].values
    w3 = df3[df3["time"] < 6.0][["nnd", "polarisation"]].values
    assert np.allclose(w1, w3)

    # Bootstrap CI bounds invariant
    mat = np.vstack([df3["polarisation"].values, df1["polarisation"].values])
    m, lo, hi = bootstrap_ci_matrix(mat, n_boot=200, seed=5)
    assert np.all(lo <= m + 1e-12) and np.all(m <= hi + 1e-12)


def test_dynamic_p_value_formatting():
    assert "0.655" not in format_p_sig(0.234)
    assert "0.234" in format_p_sig(0.234)
    assert "0.015" not in format_p_sig(0.0312)
    assert "0.0312" in format_p_sig(0.0312)
