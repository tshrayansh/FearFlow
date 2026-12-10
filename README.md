# FearFlow

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Agent-based model of alarm-cue sensing, observable-kinematic visual transmission, social buffering, and collective motion in shoaling zebrafish (*Danio rerio*).

Project website and full methods/results: [https://tshrayansh.github.io/FearFlow/](https://tshrayansh.github.io/FearFlow/) ([docs/index.html](docs/index.html))

## Overview and motivation

When zebrafish (*Danio rerio*) encounter epidermal alarm substance (*Schreckstoff*), individuals exhibit erratic darting, freezing, and increased shoal cohesion (Speedie & Gerlai, 2008; Mathuru et al., 2012). In free-swimming tank experiments, direct chemosensory detection and visual observation of startled neighbours occur together, making it difficult to separate their contributions. Conversely, barrier-separated assays isolate visual transmission (Silva et al., 2019; Akinrinade et al., 2023) but prevent free shoal reorganization.

FearFlow provides a 2D agent-based simulation framework to test how localized chemical cues, 2D visual occlusion, observable movement anomalies, and calm-neighbour buffering interact in a moving shoal, and how alarm-induced spacing changes feed back onto social transmission.

## Model description

The model simulates $N = 50$ point agents in continuous 2D space (`dt = 0.05 s`, `90 s` total duration, `25 s` equilibration warm-up) in an unbounded domain (`boundary_mode = "open"`, with `"walled"` available in `SimulationConfig`).

### Collective motion

Agents follow metric Couzin interaction zones ([`zebrafish_alarm_abm/kinematics.py`](zebrafish_alarm_abm/kinematics.py)) with a $60^\circ$ posterior blind cone and 2D angular line-of-sight occlusion (`body_width = 0.25 BL`; Strandburg-Peshkin et al., 2013). Personal-space repulsion compresses smoothly with internal defensive arousal $F_i(t) \in [0, 1]$ from `r_repulsion_calm = 1.9 BL` toward `r_repulsion_alarm = 1.15 BL` (hard core `0.65 BL`), allowing alarm-induced shoal tightening without baseline repulsion-floor locking. Steering turns are clamped by `omega_max` and perturbed by Wiener angular noise scaled by $\sqrt{\Delta t}$.

### Alarm sensing, visual transmission, and buffering

At `t = 25.0 s`, a Gaussian chemical cue (`cue_sigma = 2.5 BL`) is placed ahead and lateral to the shoal centroid for `3.0 s` and decays with time constant `1.2 s` ([`zebrafish_alarm_abm/contagion.py`](zebrafish_alarm_abm/contagion.py)).

Each agent tracks continuous defensive arousal $F_i(t)$, sensory habituation $R_i(t) \in [0, 1]$, and a discrete motor mode $M_i(t) \in \{\text{Calm}, \text{Darting}, \text{Freezing}\}$:

- **Direct olfactory drive:** Proportional to Gaussian cue concentration above `cue_min_conc = 0.15`.
- **Visual social drive:** In biological conditions, observers detect distress solely from observable neighbour kinematics within `r_soc = 5.5 BL` (`speed >= 4.8 BL/s`, `|turn_rate| >= 7.5 rad/s`, or freezing `speed <= 0.5 BL/s`). Social excitation scales as $\beta_{\mathrm{soc}} \max(0, f_{\mathrm{dist},i} - \Theta_{\mathrm{soc}})$ (Rosenthal et al., 2015).
- **Social buffering and habituation:** Unoccluded calm neighbours accelerate arousal decay via `gamma_buffer * f_calm` (Faustino et al., 2017), while $R_i(t)$ attenuates sustained drive to prevent perpetual self-excitation.
- **Primary cause tracking:** Each agent's first transition out of `Calm` ($F_i \ge 0.40$) is tagged as chemical (`ORIGIN_CHEM`), visual (`ORIGIN_SOC`), or spontaneous (`ORIGIN_SPONT`), so cumulative primary fractions sum to $\le 1.0$.

### Experimental conditions

Four conditions (`C1`–`C4`) are run across $n = 30$ paired common-random-number seeds (`1001`–`1030`):

- **C1 (Undisturbed baseline):** $\alpha_{\mathrm{chem}} = 0$, $\beta_{\mathrm{soc}} = 0$.
- **C2 (Direct chemical cue only):** $\alpha_{\mathrm{chem}} = 4.0\text{ s}^{-1}$, $\beta_{\mathrm{soc}} = 0$.
- **C3 (Full coupled contagion):** $\alpha_{\mathrm{chem}} = 4.0\text{ s}^{-1}$, $\beta_{\mathrm{soc}} = 1.55\text{ s}^{-1}$, observable kinematic detection and state-dependent movement.
- **C4 (Movement-decoupled control):** $\alpha_{\mathrm{chem}} = 4.0\text{ s}^{-1}$, $\beta_{\mathrm{soc}} = 1.55\text{ s}^{-1}$, with movement locked to calm baseline (`decoupled_kinematics=True`) while emitting a visual alarm flag to isolate the effect of spatial/kinematic reorganization.

## Repository structure

```text
FearFlow/
├── README.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── run.py
├── zebrafish_alarm_abm/
│   ├── __init__.py
│   ├── config.py
│   ├── contagion.py
│   ├── kinematics.py
│   ├── metrics.py
│   ├── run_experiments.py
│   ├── simulator.py
│   └── tests/
│       └── test_abm.py
├── results/
│   ├── core_experiments_summary.csv
│   ├── core_experiments_timeseries.csv.gz
│   ├── hypothesis_test_results.csv
│   ├── sensitivity_sweep_summary.csv
│   ├── validation_statistics.csv
│   └── validation_suite_summary.csv
├── figures/
│   ├── fig1_model_architecture.{png,svg}
│   ├── fig2_validation_controls.{png,svg}
│   ├── fig3_dynamics_and_causality.{png,svg}
│   ├── fig4_statespace_tightening.{png,svg}
│   └── fig5_phase_diagram.{png,svg}
└── docs/
    ├── .nojekyll
    ├── *.html
    └── assets/
```

## Installation and requirements

Requires Python 3.10 or later and the packages listed in [`requirements.txt`](requirements.txt) (`numpy`, `scipy`, `pandas`, `matplotlib`, `pytest`).

```bash
git clone https://github.com/tshrayansh/FearFlow.git
cd FearFlow
pip install -r requirements.txt
```

## Running the simulation

Run the unit and integration tests:

```bash
pytest -v
```

Regenerate statistical tables (`results/hypothesis_test_results.csv`, `results/validation_statistics.csv`) and figures (`figures/*.png`, `figures/*.svg`, and `docs/assets/figures/*.svg`) from cached simulation datasets:

```bash
python3 run.py
```

Re-run all 628 simulations from scratch (120 core runs, 400 sensitivity-grid runs, and 108 validation runs):

```bash
python3 run.py --rerun --workers 4
```

## Parameters and configuration

All model parameters and condition presets are defined in [`SimulationConfig`](zebrafish_alarm_abm/config.py) and `get_condition_config()`. Key defaults:

| Parameter | Default | Units | Description |
| :--- | :---: | :---: | :--- |
| `num_agents` | `50` | agents | Shoal size |
| `dt`, `t_total`, `t_warmup` | `0.05`, `90.0`, `25.0` | s | Time step, duration, and equilibration window |
| `t_cue_end`, `tau_cue_decay` | `28.0`, `1.2` | s | Chemical pulse end and exponential decay constant |
| `r_repulsion_calm`, `_alarm` | `1.9`, `1.15` | BL | Calm and alarmed personal-space radii |
| `r_orientation`, `r_attraction` | `5.0`, `12.0` | BL | Couzin alignment and attraction radii |
| `blind_angle`, `body_width` | `1.047`, `0.25` | rad, BL | Posterior blind cone ($60^\circ$) and occlusion width |
| `v_calm`, `v_dart`, `v_freeze` | `3.0`, `6.5`, `0.0` | BL/s | Calm, darting, and freezing speeds |
| `noise_sd_calm`, `noise_sd_dart` | `0.42`, `1.5` | $\text{rad}/\sqrt{\text{s}}$ | Angular diffusion coefficients |
| `cue_sigma`, `alpha_chem` | `2.5`, `4.0` | BL, $\text{s}^{-1}$ | Gaussian plume width and olfactory drive |
| `r_soc`, `theta_soc`, `beta_soc` | `5.5`, `0.22`, `1.55` | BL, –, $\text{s}^{-1}$ | Visual sensing radius, threshold, and contagion rate |
| `gamma_decay`, `gamma_buffer` | `0.22`, `0.28` | $\text{s}^{-1}$ | Intrinsic arousal decay and calm-neighbour buffering |
| `eta_refractory`, `kappa_refractory` | `0.40`, `0.05` | $\text{s}^{-1}$ | Habituation buildup and recovery rates |

## Outputs and visualisation

Running `python3 run.py --rerun` writes replicate summaries, time series, sensitivity sweeps, and validation statistics to [`results/`](results/). Inferential comparisons across `C1`–`C4` ($n = 30$ paired replicates) use two-sided paired Wilcoxon signed-rank tests with Holm–Bonferroni correction, Cliff's $\delta$, and 2,000-resample percentile bootstrap 95% confidence intervals; zero-variance deterministic controls (`C1`, `Spont_Subcrit`) and the $5 \times 5$ sensitivity grid are summarized descriptively and via Spearman rank correlation.

Summary of generated figures in [`figures/`](figures/) (see [`docs/results.html`](docs/results.html) and [`docs/validation.html`](docs/validation.html) for full tables and captions):

- `fig1_model_architecture`: 2D occlusion/plume geometry and arousal–motor state diagram.
- `fig2_validation_controls`: Baseline stationarity (`C1`), $\Delta t$ convergence (`0.10`, `0.05`, `0.025 s`), false-alarm damping (`lambda_spont = 0.002/s`), and occlusion ablation.
- `fig3_dynamics_and_causality`: Time-series ribbons with 95% bootstrap CIs (`P_A`, `NND`, `Phi`), primary onset decomposition (`C_chem` vs. `C_soc`), and `Darting`/`Freezing` fractions.
- `fig4_statespace_tightening`: Post-warmup $(\mathrm{NND}, \Phi)$ trajectories and paired acute spacing vs. alignment shifts.
- `fig5_phase_diagram`: Mean and SD of $C_{\mathrm{soc}}$ across $(\beta_{\mathrm{soc}}, \Theta_{\mathrm{soc}})$ ($n = 16$ replicates/cell).

![Dynamics and causal decomposition across C1-C4](figures/fig3_dynamics_and_causality.png)

## Limitations

- **2D open-space idealization:** Vertical tank depth and bottom-dwelling (geotaxis) are omitted, and open boundaries allow frozen or laterally darting stragglers to drift from the shoal late in the run.
- **Continuous locomotion:** Baseline swimming uses constant cruise speed rather than zebrafish burst-and-coast bouts (Calovi et al., 2018).
- **Static plume:** Chemical cues are modelled as a localized Gaussian puff rather than advected hydrodynamic wakes.
- **Calibrated parameters:** Transmission and habituation rates are calibrated to produce non-saturated waves rather than fitted to empirical tracking trajectories. The model therefore tests mechanistic hypotheses and regime behaviour rather than estimating live-animal parameter values.
- **Movement-decoupled control (`C4`):** Because frozen kinematics produce no movement anomaly, `C4` uses an explicit non-kinematic alarm flag to isolate topological density feedback.

## References

- Akinrinade, I., Kareklas, K., Teles, M. C., Reis, T. K., Gliksberg, M., Petri, G., Levkowitz, G., & Oliveira, R. F. (2023). Evolutionarily conserved role of oxytocin in social fear contagion in zebrafish. *Science*, 379(6638), 1232–1237. [https://doi.org/10.1126/science.abq5158](https://doi.org/10.1126/science.abq5158)
- Calovi, D. S., Litchinko, A., Lecheval, V., Lopez, U., Pérez Escudero, A., Chaté, H., Sire, C., & Theraulaz, G. (2018). Disentangling and modeling interactions in fish with burst-and-coast swimming reveal distinct alignment and attraction behaviors. *PLOS Computational Biology*, 14(1), e1005933. [https://doi.org/10.1371/journal.pcbi.1005933](https://doi.org/10.1371/journal.pcbi.1005933)
- Couzin, I. D., Krause, J., James, R., Ruxton, G. D., & Franks, N. R. (2002). Collective memory and spatial sorting in animal groups. *Journal of Theoretical Biology*, 218(1), 1–11. [https://doi.org/10.1006/jtbi.2002.3065](https://doi.org/10.1006/jtbi.2002.3065)
- Faustino, A. I., Tacão-Monteiro, A., & Oliveira, R. F. (2017). Mechanisms of social buffering of fear in zebrafish. *Scientific Reports*, 7, 44329. [https://doi.org/10.1038/srep44329](https://doi.org/10.1038/srep44329)
- Kalueff, A. V., Gebhardt, M., Stewart, A. M., et al. (2013). Towards a comprehensive catalog of zebrafish behavior 1.0 and beyond. *Zebrafish*, 10(1), 70–86. [https://doi.org/10.1089/zeb.2012.0861](https://doi.org/10.1089/zeb.2012.0861)
- Mathuru, A. S., Kibat, C., Cheong, W. F., Shui, G., Wenk, M. R., Friedrich, R. W., & Jesuthasan, S. (2012). Chondroitin fragments are odorants that trigger fear behavior in fish. *Current Biology*, 22(6), 538–544. [https://doi.org/10.1016/j.cub.2012.01.061](https://doi.org/10.1016/j.cub.2012.01.061)
- Miller, N., & Gerlai, R. (2012). From schooling to shoaling: patterns of collective motion in zebrafish (*Danio rerio*). *PLOS ONE*, 7(11), e48865. [https://doi.org/10.1371/journal.pone.0048865](https://doi.org/10.1371/journal.pone.0048865)
- Poel, W., Daniels, B. C., Sosna, M. M. G., Twomey, C. R., Leblanc, S. P., Couzin, I. D., & Romanczuk, P. (2022). Subcritical escape waves in schooling fish. *Science Advances*, 8(25), eabm6385. [https://doi.org/10.1126/sciadv.abm6385](https://doi.org/10.1126/sciadv.abm6385)
- Rosenthal, S. B., Twomey, C. R., Hartnett, A. T., Wu, H. S., & Couzin, I. D. (2015). Revealing the hidden networks of interaction in mobile animal groups allows prediction of complex behavioral contagion. *PNAS*, 112(15), 4690–4695. [https://doi.org/10.1073/pnas.1420068112](https://doi.org/10.1073/pnas.1420068112)
- Silva, P. F., Garcia de Leaniz, C., & Luchiari, A. C. (2019). Fear contagion in zebrafish: a behaviour affected by familiarity. *Animal Behaviour*, 153, 95–103. [https://doi.org/10.1016/j.anbehav.2019.05.004](https://doi.org/10.1016/j.anbehav.2019.05.004)
- Sosna, M. M. G., Twomey, C. R., Bak-Coleman, J., Poel, W., Daniels, B. C., Romanczuk, P., & Couzin, I. D. (2019). Individual and collective encoding of risk in animal groups. *PNAS*, 116(41), 20556–20561. [https://doi.org/10.1073/pnas.1905585116](https://doi.org/10.1073/pnas.1905585116)
- Speedie, N., & Gerlai, R. (2008). Alarm substance induced behavioral responses in zebrafish (*Danio rerio*). *Behavioural Brain Research*, 188(1), 168–177. [https://doi.org/10.1016/j.bbr.2007.10.031](https://doi.org/10.1016/j.bbr.2007.10.031)
- Strandburg-Peshkin, A., Twomey, C. R., Bode, N. W. F., et al. (2013). Visual sensory networks and effective information transfer in mobile animal groups. *Current Biology*, 23(17), R709–R711. [https://doi.org/10.1016/j.cub.2013.07.059](https://doi.org/10.1016/j.cub.2013.07.059)

## Citation and licence

**Author:** Shrayansh Tiwari (`@tshrayansh`)  
Copyright © 2026 Shrayansh Tiwari. Released under the MIT License ([`LICENSE`](LICENSE)).

FearFlow is an independent research project developed by Shrayansh Tiwari and is not affiliated with any laboratory or institution. Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
