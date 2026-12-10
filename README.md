# FearFlow: Zebrafish Alarm Contagion & Collective Behaviour ABM
### *In Silico* Disambiguation of Olfactory Alarm Sensing, Observable-Kinematic Visual Contagion, and Social Buffering in *Danio rerio*

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-9%20passed-brightgreen.svg)](zebrafish_alarm_abm/tests/test_abm.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Shrayansh (`@tshrayansh`)  
**GitHub Pages Source:** [`docs/index.html`](docs/index.html)

---

## 1. Overview

**FearFlow (v2)** is a modular, pure-Python 2D agent-based model (ABM) of socially transmitted defensive behaviour and collective reorganization in shoaling zebrafish (*Danio rerio*). It investigates how localized chemical alarm cues (*Schreckstoff*), observable antipredator movement kinematics (erratic darting and freezing), 2D line-of-sight visual occlusion, and calm-neighbour social buffering interact to shape group-level alarm propagation and spatial cohesion.

> **Epistemic Scope Note:** FearFlow is an *in silico* mechanistic model. All quantitative outputs, figures, and hypothesis tests reported here are computational simulation results designed to test causal mechanisms and generate falsifiable predictions—not direct empirical measurements from live fish.

---

## 2. Scientific Motivation

Empirical studies of zebrafish alarm responses fall into two complementary but disconnected paradigms:
1. **Whole-tank chemical assays** preserve free-swimming collective dynamics and shoal tightening (Speedie & Gerlai, 2008), but fluid dispersion and visual social observation occur simultaneously, making it impossible to separate direct olfactory detection from visual contagion.
2. **Barrier-separated demonstrator–observer assays** cleanly isolate visual transmission from chemical contact (Suboski et al., 1990; Silva et al., 2019; Akinrinade et al., 2023), but rigid partitions prevent dynamic neighbour rearrangement, 2D visual occlusion, and shoal tightening.

FearFlow bridges this gap *in silico* by testing whether strictly observable kinematic cues—filtered through 2D angular occlusion and tempered by social buffering—can drive realistic alarm cascades and structural feedback in a freely moving shoal.

---

## 3. Research Question & Objectives

**Central Research Question:**  
*In a freely shoaling zebrafish group exposed to a localized chemical alarm pulse, how do observable antipredator kinematics (darting and freezing), 2D visual occlusion, and calm-neighbour social buffering interact to determine whether alarm propagates as a damped wave or a shoal-wide cascade—and how does alarm-induced shoal tightening feed back onto transmission?*

**Objectives:**
1. Maintain a wall-free, dimensionally consistent Couzin shoaling baseline matching empirical zebrafish spacing ($\text{NND}_0 \approx 1.8\text{ BL}$) without repulsion-floor locking.
2. Replace hidden-state ("telepathic") contagion with strictly observable neighbour kinematics (speed bursts, high turning rates, and immobility) filtered by 2D angular occlusion.
3. Incorporate continuous defensive arousal $F_i(t)$, sensory habituation $R_i(t)$, calm-neighbour social buffering, and biphasic `Darting` / `Freezing` motor states.
4. Quantify causal pathway contributions (`C1`–`C4`), numerical convergence, false-alarm robustness, and parameter regime boundaries using assumption-checked non-parametric statistics.

---

## 4. Biological Background

- **Chemical Alarm Signalling (*Schreckstoff*):** Mechanical epidermal injury releases chondroitin fragments that activate olfactory crypt neurons and mediodorsal olfactory bulb circuits, triggering erratic zig-zag darting, freezing/slow swimming, and increased shoal cohesion (von Frisch, 1938, 1941; Speedie & Gerlai, 2008; Mathuru et al., 2012; Kalueff et al., 2013).
- **Visual Fear Contagion & Oxytocinergic Control:** Naive zebrafish observing distressed conspecifics across transparent barriers adopt freezing and erratic antipredator behaviour; this social fear contagion requires intact oxytocin (`oxt` / `oxtr`) signalling mediating recognition of conspecific distress rather than simple motor mimicry (Hall & Suboski, 1995; Silva et al., 2019; Akinrinade et al., 2023).
- **Social Buffering:** Visual and olfactory cues from calm shoalmates attenuate threat-induced freezing in zebrafish, with visual cues exerting the strongest buffering effect (Faustino et al., 2017).
- **Sensory Networks, Risk Packing & Subcriticality:** In schooling fish, visual line-of-sight occlusion shapes interaction topology (Strandburg-Peshkin et al., 2013), startle cascades follow fractional contagion rules driven by fast-start kinematics (Rosenthal et al., 2015; Herbert-Read et al., 2015), alarm cues increase local packing density to facilitate risk transfer (Sosna et al., 2019), and natural schools operate in a subcritical regime to avoid false-alarm cascades unless risk escalates (Poel et al., 2022).

---

## 5. Model Description

FearFlow simulates $N = 50$ agents for $T = 90.0\text{ s}$ at integration step $\Delta t = 0.05\text{ s}$ ($20\text{ Hz}$, $1{,}800$ steps) in a 2D continuous open-water domain (`boundary_mode = "open"`, with optional `"walled"` tank mode). Following a $25.0\text{ s}$ equilibration warm-up (`t_warmup = 25.0 s`), a localized Gaussian *Schreckstoff* pulse is anchored ahead and lateral to the shoal centroid for $3.0\text{ s}$ ($t \in [25.0, 28.0]\text{ s}$) and decays exponentially ($\tau_{\text{cue}} = 1.2\text{ s}$).

Each agent tracks:
- Position $\mathbf{x}_i(t) \in \mathbb{R}^2$, heading $\theta_i(t) \in [-\pi, \pi)$, speed $v_i(t)$, and absolute angular speed $|\dot{\theta}_i(t)|$.
- Continuous defensive arousal $F_i(t) \in [0, 1]$ and sensory habituation/refractory fatigue $R_i(t) \in [0, 1]$.
- Observable motor mode $M_i(t) \in \{\text{Calm }(0),\; \text{Darting }(1),\; \text{Freezing }(2)\}$.
- Mutually exclusive primary onset tag (`ORIGIN_NONE`, `ORIGIN_CHEM`, `ORIGIN_SOC`, `ORIGIN_SPONT`), guaranteeing $C_{\text{chem}} + C_{\text{soc}} + C_{\text{spont}} \le 1.0$.

---

## 6. Collective-Motion Framework

Agents interact via state-dependent metric Couzin zones ([`zebrafish_alarm_abm/kinematics.py`](zebrafish_alarm_abm/kinematics.py)):
- **2D Visual Field & Line-of-Sight Occlusion:** Orientation ($r_o = 5.0\text{ BL}$) and attraction ($r_a = 12.0\text{ BL}$) exclude a $60^\circ$ posterior blind cone and apply exact 2D angular occlusion using fish body width $b = 0.25\text{ BL}$ (Strandburg-Peshkin et al., 2013).
- **Arousal-Dependent Personal Space:** Calm personal-space repulsion ($r_{\text{rep,calm}} = 1.9\text{ BL}$) compresses smoothly with arousal toward $r_{\text{rep,alarm}} = 1.15\text{ BL}$ (hard core $r_{\text{hard}} = 0.65\text{ BL}$), preventing baseline repulsion-floor locking and allowing genuine alarm-induced shoal tightening.
- **Dimensionally Consistent Steering:** Social steering is clamped by maximum angular speed $\omega_{\max}(M_i)\Delta t$ and perturbed by Wiener angular diffusion $\varepsilon_i \sim \mathcal{N}(0, \sigma(M_i)^2 \Delta t)$ scaled by $\sqrt{\Delta t}$. Exact zero-force cancellation preserves $\theta_i(t)$ rather than defaulting to `0 rad`. Freezing agents remain stationary ($v_i = 0, \Delta\theta_i = 0$).

---

## 7. Fear-Transmission Mechanisms

- **Direct Chemical Drive ($\lambda_{\mathrm{chem},i}$):** Gaussian concentration field $C(\mathbf{x}_i, t)$ above detection floor $C_{\min} = 0.15$ drives arousal at rate $\alpha_{\mathrm{chem}} = 4.0\text{ s}^{-1}$.
- **Observable-Kinematic Visual Contagion ($\lambda_{\mathrm{soc},i}$):** Under biological condition `C3` (`telepathic_mode=False`, `decoupled_kinematics=False`), an unoccluded neighbour $j$ within $r_{\mathrm{soc}} = 5.5\text{ BL}$ appears distressed **strictly if** $v_j \ge 4.8\text{ BL/s}$, $|\dot{\theta}_j| \ge 7.5\text{ rad/s}$, or $v_j \le 0.5\text{ BL/s}$. Let $f_{\mathrm{dist},i}$ be the fraction of visible neighbours appearing distressed; then $\lambda_{\mathrm{soc},i} = \beta_{\mathrm{soc}} \max(0, f_{\mathrm{dist},i} - \Theta_{\mathrm{soc}})$.
- **Social Buffering & Habituation:** Visibly calm neighbours ($f_{\mathrm{calm},i} = 1 - f_{\mathrm{dist},i}$) accelerate arousal decay via $\gamma_{\mathrm{buffer}} f_{\mathrm{calm},i}$, while sensory adaptation $R_i(t)$ attenuates sustained excitation by $(1 - R_i)$ to prevent unbiological perpetual panic loops.

---

## 8. Mathematical Formulation

1. **Chemical Plume Field:**
   $$C(\mathbf{x}, t) = g(t)\exp\!\left(-\frac{\|\mathbf{x} - \mathbf{p}_{\mathrm{cue}}\|^2}{2\sigma_{\mathrm{cue}}^2}\right), \qquad g(t) = \begin{cases} 1, & t_{\mathrm{on}} \le t \le t_{\mathrm{off}} \\ \exp\!\big(-(t - t_{\mathrm{off}})/\tau_{\mathrm{cue}}\big), & t > t_{\mathrm{off}} \end{cases}$$
2. **Arousal & Habituation ODEs:**
   $$\frac{dF_i}{dt} = \big[\lambda_{\mathrm{chem},i}(t) + \beta_{\mathrm{soc}}\max(0, f_{\mathrm{dist},i} - \Theta_{\mathrm{soc}})\big](1 - R_i)(1 - F_i) - \big(\gamma_{\mathrm{decay}} + \gamma_{\mathrm{buffer}} f_{\mathrm{calm},i}\big)F_i$$
   $$\frac{dR_i}{dt} = \eta_{\mathrm{ref}}\,\mathbb{I}[M_i \neq \text{Calm}]\,(1 - R_i) - \kappa_{\mathrm{ref}}\,\mathbb{I}[M_i = \text{Calm}]\,R_i$$
3. **Motor Mode Hysteresis:** `Calm -> Darting` when $F_i \ge 0.40$; `Darting -> Freezing` at stochastic rate $\lambda_{\mathrm{freeze}} = 0.06\text{ s}^{-1}$; `Freezing -> Darting/Calm` at $\gamma_{\mathrm{unfreeze}} = 0.25\text{ s}^{-1}$; return to `Calm` when $F_i < 0.15$.

---

## 9. Model Assumptions & Limitations

- **2D Projection:** Omits vertical depth and bottom-dwelling (geotaxis), a prominent zebrafish anxiety marker (Kalueff et al., 2013).
- **Continuous Cruise Speed:** Approximates baseline zebrafish burst-and-coast bouts (Calovi et al., 2018; Harpaz et al., 2021) with continuous speed $v_0 = 3.0\text{ BL/s}$.
- **Static Decaying Plume:** Models a localized Gaussian puff rather than hydrodynamic wake advection.
- **Homogeneous Agents:** Omits individual variation in boldness, familiarity (Silva et al., 2019), or stress resilience.
- **Calibrated Contagion Rates:** Transition parameters ($\beta_{\mathrm{soc}}, \Theta_{\mathrm{soc}}, \eta_{\mathrm{ref}}$) are calibrated for non-saturated wave regimes rather than fitted to empirical tracking trajectories; hence regime sweeps (Figure 5) accompany baseline comparisons.

---

## 10. Repository Structure

```text
FearFlow/
├── README.md                          # Project overview, methods, verified results & captions
├── CITATION.cff                       # Machine-readable citation metadata
├── LICENSE                            # MIT License
├── requirements.txt                   # Minimal Python dependencies
├── run.py                             # Top-level entrypoint (--rerun, --workers)
├── zebrafish_alarm_abm/               # Authoritative simulation package
│   ├── __init__.py                    # Package exports
│   ├── config.py                      # SimulationConfig, states, C1-C4 condition factory
│   ├── kinematics.py                  # Geometry, 2D occlusion, Couzin forces, sqrt(dt) steering
│   ├── contagion.py                   # Plume drive, observable distress, buffering, arousal ODE
│   ├── metrics.py                     # Frame metrics, replicate summaries, bootstrap CIs
│   ├── simulator.py                   # Single-replicate simulation loop & CRN cue anchoring
│   ├── run_experiments.py             # Batch runner, statistical tests & SVG/PNG figures
│   └── tests/
│       └── test_abm.py                # 9 deterministic unit & integration tests
├── results/                           # Authoritative simulation & statistical datasets
│   ├── core_experiments_summary.csv
│   ├── core_experiments_timeseries.csv.gz
│   ├── hypothesis_test_results.csv
│   ├── sensitivity_sweep_summary.csv
│   ├── validation_suite_summary.csv
│   └── validation_statistics.csv
├── figures/                           # Publication figures (SVG + 300 DPI PNG, Figures 1-5)
└── docs/                              # Static GitHub Pages site (plain HTML5/CSS/KaTeX/SVG)
```

---

## 11. Installation & Dependencies

```bash
git clone https://github.com/tshrayansh/FearFlow.git
cd FearFlow
pip install -r requirements.txt
```

Required packages ([`requirements.txt`](requirements.txt)): `numpy>=1.22.0`, `scipy>=1.8.0`, `pandas>=1.4.0`, `matplotlib>=3.5.0`, `pytest>=7.0.0`.

---

## 12. Instructions for Running the Project

```bash
# 1. Verify all 9 unit and integration tests
pytest -v

# 2. Regenerate statistical tables, validation checks & all 5 SVG/PNG figures from cached results/
python3 run.py

# 3. Recompute all 628 stochastic runs from scratch (120 core + 400 grid + 108 validation)
python3 run.py --rerun --workers 4
```

---

## 13. Parameter Descriptions (`zebrafish_alarm_abm/config.py`)

| Parameter | Default | Units | Meaning & Provenance |
| :--- | :---: | :---: | :--- |
| `num_agents` ($N$) | `50` | agents | Shoal size (Miller & Gerlai, 2012) |
| `dt`, `t_total`, `t_warmup` | `0.05`, `90.0`, `25.0` | s | 20 Hz step, 90 s run, 25 s equilibration |
| `t_cue_end`, `tau_cue_decay` | `28.0`, `1.2` | s | 3 s active flank pulse + exponential dissipation |
| `boundary_mode` | `"open"` | – | Unbounded Couzin space (`"walled"` optional) |
| `blind_angle`, `body_width` | `1.047` ($60^\circ$), `0.25` | rad, BL | $300^\circ$ FOV & 2D occlusion width (Strandburg-Peshkin et al., 2013) |
| `r_repulsion_calm`, `_alarm` | `1.9`, `1.15` | BL | Calm equilibrium spacing vs. alarm tightening (Speedie & Gerlai, 2008) |
| `r_orientation`, `r_attraction` | `5.0`, `12.0` | BL | Metric alignment & cohesion radii (Couzin et al., 2002) |
| `v_calm`, `v_dart`, `v_freeze` | `3.0`, `6.5`, `0.0` | BL/s | Cruise, darting burst, and freezing speeds (Kalueff et al., 2013) |
| `noise_sd_calm`, `noise_sd_dart` | `0.42`, `1.5` | $\text{rad}/\sqrt{\text{s}}$ | $\sqrt{\Delta t}$-scaled angular diffusion |
| `omega_max_calm`, `omega_max_dart` | `5.0`, `14.0` | rad/s | Max steering turn rate |
| `cue_sigma`, `alpha_chem` | `2.5`, `4.0` | BL, $\text{s}^{-1}$ | Gaussian plume width & olfactory drive |
| `r_soc`, `theta_soc`, `beta_soc` | `5.5`, `0.22`, `1.55` | BL, –, $\text{s}^{-1}$ | Visual contagion radius, threshold, and drive (Rosenthal et al., 2015) |
| `v_obs_dart_thresh`, `omega_obs_dart_thresh`, `v_obs_freeze_thresh` | `4.8`, `7.5`, `0.5` | BL/s, rad/s, BL/s | Observable kinematic distress thresholds |
| `gamma_decay`, `gamma_buffer` | `0.22`, `0.28` | $\text{s}^{-1}$ | Intrinsic decay & calm-neighbour social buffering (Faustino et al., 2017) |
| `eta_refractory`, `kappa_refractory` | `0.40`, `0.05` | $\text{s}^{-1}$ | Sensory habituation buildup & calm recovery |

---

## 14. Available Outputs & Figures (with Manuscript Captions)

All quantitative CSV datasets are stored in [`results/`](results/) and all figures are exported in vector SVG and 300 DPI PNG in [`figures/`](figures/).

### Figure 1 | Conceptual & Mechanistic Architecture
![Figure 1: Model Architecture](figures/fig1_model_architecture.png)

> **Figure 1 | Conceptual schematic of FearFlow v2 spatial perception, chemical exposure, and defensive arousal dynamics.**  
> **Type:** Conceptual schematic (non-empirical). **(A)** Spatial perception geometry in body lengths (BL; $2.0\text{ BL}$ scale bar). A calm focal observer $i$ (blue circle) samples neighbours within its $300^\circ$ anterior field of view (light blue sector, excluding the $60^\circ$ posterior blind cone) and sensing radius $r_{\mathrm{soc}} = 5.5\text{ BL}$, while maintaining a state-dependent personal-space buffer $r_{\mathrm{rep}}$ (dotted circle). A closer darting neighbour $j$ (red triangle, $v \ge 4.8\text{ BL/s}$) occludes the line of sight to a farther neighbour $k$ (grey triangle), while an unoccluded calm neighbour $m$ (teal circle) contributes to social buffering. The amber contours depict the offset Gaussian *Schreckstoff* plume $C(\mathbf{x}, t)$. **(B)** Continuous defensive arousal ODE $F_i(t) \in [0, 1]$ and sensory fatigue $R_i(t) \in [0, 1]$ governing hysteretic transitions between `Calm` (Mode 0; $v_0 = 3.0\text{ BL/s}, r_{\mathrm{rep}} = 1.9\text{ BL}$), `Darting` (Mode 1; $v = 6.5\text{ BL/s}, r_{\mathrm{rep}} \to 1.15\text{ BL}$), and `Freezing` (Mode 2; $v = 0.0\text{ BL/s}, \omega = 0$). **Qualification:** Threshold values and motor rules are model specifications evaluated in simulations rather than directly measured physiological constants.

---

### Figure 2 | Baseline Stability & Validation Suite
![Figure 2: Validation Controls](figures/fig2_validation_controls.png)

> **Figure 2 | Numerical convergence, baseline stationarity, false-alarm damping, and 2D occlusion ablation in simulated shoals.**  
> **Type:** Simulation outputs (`results/core_experiments_timeseries.csv.gz` and `results/validation_suite_summary.csv`). **(A)** Post-equilibration undisturbed baseline (`C1`, $n = 30$ replicates, $N = 50$ agents, $t \in [15, 90]\text{ s}$) showing ensemble mean and 2,000-resample 95% percentile bootstrap CIs for Mean Nearest-Neighbour Distance (solid steel blue line, left axis, [BL]) and Group Polarisation $\Phi$ (dashed teal line, right axis, dimensionless), as identified in the inset legend. Both metrics remain stationary ($\mathrm{NND} \approx 1.80\text{ BL}$, $\Phi \approx 0.96$) with zero wall collisions. **(B)** Time-step convergence across $\Delta t \in \{0.10, 0.05, 0.025\}\text{ s}$ ($n = 12$ paired seeds per step size, `C3` configuration), plotting peak alarm prevalence $P_{A,\max}$ as boxplots (median, IQR, whiskers) with individual replicates. Omnibus paired Friedman test confirms step-size sensitivity ($\chi^2_F(2) = 8.52, p = 0.0141$): $\Delta t = 0.10\text{ s}$ under-resolves fast turns relative to $0.05\text{ s}$ (paired Wilcoxon $W = 10.5, p = 0.0215$), whereas $\Delta t = 0.05\text{ s}$ and $0.025\text{ s}$ are statistically indistinguishable ($W = 26.5, p = 0.949$). **(C)** Primary social contagion incidence $C_{\mathrm{soc}}$ ($n = 12$ replicates per group) under spontaneous false-startle noise without chemical cue ($\lambda_{\mathrm{spont}} = 0.002\text{ s}^{-1}, \beta_{\mathrm{soc}} = 1.55\text{ s}^{-1}$; all 12 replicates $C_{\mathrm{soc}} = 0.000$, descriptive only), compared against `C3` with 2D occlusion enabled ($0.473 \pm 0.185$) versus disabled ($0.610 \pm 0.132$; paired Wilcoxon $W = 7.5, p = 0.0098$, Cliff's $\delta = +0.55$). **Qualification:** Results demonstrate internal numerical consistency and ablation sensitivity within the 2D ABM.

---

### Figure 3 | Collective Dynamics & Causal Decomposition
![Figure 3: Dynamics and Causality](figures/fig3_dynamics_and_causality.png)

> **Figure 3 | Temporal dynamics, causal pathway decomposition, and biphasic defensive motor repertoire across experimental conditions.**  
> **Type:** Simulation outputs ($n = 30$ paired common-random-number replicates per condition, $N = 50$ agents per shoal; `results/core_experiments_summary.csv` and `results/core_experiments_timeseries.csv.gz`). **(A–C)** Ensemble mean trajectories (solid lines for `C1` steel blue, `C2` ochre, `C3` crimson; dashed purple line for `C4` so coinciding `C1` trajectories remain visible) with shaded 2,000-resample 95% percentile bootstrap CIs over $t \in [15, 90]\text{ s}$; vertical amber band marks the $3\text{ s}$ chemical pulse ($25\text{–}28\text{ s}$). **(A)** Total alarm prevalence $P_A(t)$: visual contagion (`C3`, peak $0.788 \pm 0.167$) amplifies alarm beyond direct chemical exposure alone (`C2`, $0.299 \pm 0.028$). **(B)** Mean NND [BL] (dotted reference line at baseline equilibrium $1.80\text{ BL}$): `C3` tightens acutely to $1.473 \pm 0.153\text{ BL}$ during $t \in [25, 40]\text{ s}$ before straggler dispersion post-bout. **(C)** Group polarisation $\Phi(t)$: `C3` drops from $0.956 \pm 0.004$ to $0.581 \pm 0.126$ acutely and recovers to $0.917 \pm 0.074$ by $t \in [75, 90]\text{ s}$. **(D)** Mutually exclusive primary incidence fractions ($C_{\mathrm{chem}}$ teal, $C_{\mathrm{soc}}$ cobalt; boxplots + replicate dots). Holm-corrected paired Wilcoxon tests confirm both visual amplification (`C3` vs. `C2` $C_{\mathrm{soc}}$: $W = 0.0, p_{\mathrm{holm}} = 6.57 \times 10^{-6}, \delta = +1.00$) and kinematic/density feedback (`C3` $0.527 \pm 0.143$ vs. `C4` $0.345 \pm 0.153$: $W = 63.5, p_{\mathrm{holm}} = 5.07 \times 10^{-4}, \delta = +0.65$; *** $p_{\mathrm{holm}} &lt; 0.001$). **(E)** `C3` motor repertoire separating `Darting` (Mode 1, crimson) and `Freezing` (Mode 2, slate, peak $0.119 \pm 0.046$). **Qualification:** `C4` isolates movement-topology feedback using an explicit visual flag while movement remains calm, whereas `C3` uses strictly observable neighbour kinematics.

---

### Figure 4 | State-Space Trajectory & Replicate Shifts
![Figure 4: State-Space and Tightening](figures/fig4_statespace_tightening.png)

> **Figure 4 | Collective state-space trajectory and replicate-level geometric reorganization across conditions.**  
> **Type:** Simulation outputs ($n = 30$ paired replicates per condition; $t \ge 15\text{ s}$ post-equilibration). **(A)** Ensemble-mean path in the $(\mathrm{NND}, \Phi)$ plane: `C1` remains stationary at the baseline equilibrium (open blue circle at $1.80\text{ BL}, 0.96$), `C2` (ochre line) exhibits a modest excursion, and `C3` (dots coloured by simulation time $t$ with progression arrows) plunges from cue onset ($t = 25\text{ s}$, blue circle) through acute tightening and alignment loss (red triangle) before recovering in polarisation along a dispersed recovery branch ($t = 90\text{ s}$, teal square). **(B)** Replicate-level shifts in acute mean spacing ($\Delta\mathrm{NND}_{\mathrm{acute}} = \mathrm{NND}_{\mathrm{acute}} - \mathrm{NND}_{\mathrm{base}}$ [BL]) versus alignment ($\Delta\Phi_{\mathrm{acute}}$) across all 120 runs (`C1` open blue rings and `C4` purple diamonds overlap at $(0, 0)$ due to identical baseline movement). Every `C3` replicate shifts into the lower-left tightening-plus-disruption quadrant ($\Delta\mathrm{NND}_{\mathrm{acute}} = -0.324\text{ BL}$, 95% bootstrap CI $[-0.377, -0.268]$; paired Wilcoxon vs. `C1` $W = 1.0, p_{\mathrm{holm}} = 1.86 \times 10^{-8}, \delta = -0.933$). **Qualification:** Post-bout $\mathrm{NND} &gt; 2.0\text{ BL}$ in Panel (A) reflects temporary stragglers separated from the cruising shoal after freezing or lateral darting.

---

### Figure 5 | Parameter Phase Diagram & Transition Variability
![Figure 5: Phase Diagram](figures/fig5_phase_diagram.png)

> **Figure 5 | Regime boundary and transition variability across visual contagion rate ($\beta_{\mathrm{soc}}$) and fractional threshold ($\Theta_{\mathrm{soc}}$).**  
> **Type:** Simulation sensitivity sweep ($5 \times 5$ grid, $n = 16$ replicates per cell, $400$ total runs using `C3` configuration; `results/sensitivity_sweep_summary.csv`). **(A)** Mean primary social contagion incidence $C_{\mathrm{soc}}$ across $\beta_{\mathrm{soc}} \in [0.0, 3.0]\text{ s}^{-1}$ and $\Theta_{\mathrm{soc}} \in [0.05, 0.40]$. **(B)** Within-cell replicate standard deviation $\mathrm{SD}(C_{\mathrm{soc}})$, peaking ($\mathrm{SD} = 0.16\text{–}0.24$) along the diagonal transition ridge separating damped subcritical responses (bottom-right) from broad supercritical cascades (top-left). Asterisks and the dashed black rectangle mark the calibrated `C3` parameter pair ($\beta_{\mathrm{soc}} = 1.55\text{ s}^{-1}, \Theta_{\mathrm{soc}} = 0.22$; grid cell mean $0.43 \pm 0.16$). **Qualification:** Global monotonic trends across the grid are quantified via Spearman rank correlation ($\beta_{\mathrm{soc}}$: $\rho = +0.734, p = 9.14 \times 10^{-69}$; $\Theta_{\mathrm{soc}}$: $\rho = -0.498, p = 1.82 \times 10^{-26}$); pairwise cell-by-cell inferential $p$-values are deliberately omitted to prevent exploratory multiple-testing artifacts.

---

## 15. Statistical Analysis & Validation Procedures

- **Independent Unit of Analysis:** All inferential tests operate strictly on independent stochastic replicates ($n = 30$ paired CRN seeds for core hypotheses; $n = 12$ for validation groups). Individual agents ($N = 50$) and time frames ($1{,}800$ steps) are **never** treated as independent samples (avoiding pseudoreplication).
- **Assumption Checking & Test Selection:** Shapiro–Wilk tests on paired differences (`results/hypothesis_test_results.csv`) revealed non-normality in 4 of 7 core contrasts (`H1 peak_pa` $p = 0.0082$, `H1 c_soc` $p = 0.0072$, `H2b acute_phi` $p = 0.0106$, `H4 recovery` $p = 0.0099$). Consequently, all core contrasts use **two-sided paired Wilcoxon signed-rank tests**, **Holm–Bonferroni step-down multiplicity correction** across all 7 hypotheses, **Cliff's $\delta$** effect sizes, and **2,000-resample percentile bootstrap 95% CIs** for paired mean differences.
- **Validation Tests (`results/validation_statistics.csv`):** Paired Friedman ($\chi^2_F(2) = 8.52, p = 0.0141$) + paired Wilcoxon for $\Delta t$ convergence; paired Wilcoxon ($W = 7.5, p = 0.0098$) for occlusion ablation; Kruskal–Wallis ($H(2) = 19.22, p = 6.69 \times 10^{-5}$) for shoal size scaling ($N \in \{25, 50, 100\}$).
- **Where Inferential Testing Was Deliberately Omitted:** Zero-variance deterministic controls (`C1` baseline `peak_pa = 0`, `Spont_Subcrit` `c_soc = 0.000` across all 12 seeds) are reported descriptively without forced $p$-values, and the $5 \times 5$ parameter sweep is summarized via cell means/SDs and global Spearman rank correlations rather than 300 pairwise cell tests.

---

## 16. Reproducibility Instructions

1. Ensure Python $\ge 3.10$ and dependencies from [`requirements.txt`](requirements.txt) are installed.
2. Run `pytest -v` to confirm all 9 deterministic tests pass.
3. Run `python3 run.py --rerun --workers 4` to regenerate all CSVs in `results/` and all SVG/PNG figures in `figures/` and `docs/assets/figures/`. Fixed master seeds (`1001–1030` core, `5001–5016` grid, `7001–7012` validation) ensure exact seed-level reproducibility.

---

## 17. Verified Scientific References

1. **Akinrinade, I., Kareklas, K., Teles, M. C., Reis, T. K., Gliksberg, M., Petri, G., Levkowitz, G., & Oliveira, R. F.** (2023). Evolutionarily conserved role of oxytocin in social fear contagion in zebrafish. *Science*, 379(6638), 1232–1237. [doi:10.1126/science.abq5158](https://doi.org/10.1126/science.abq5158)
2. **Brandl, H. B., Pruessner, J. C., & Farine, D. R.** (2022). The social transmission of stress in animal collectives. *Proceedings of the Royal Society B*, 289(1974), 20212158. [doi:10.1098/rspb.2021.2158](https://doi.org/10.1098/rspb.2021.2158)
3. **Calovi, D. S., Litchinko, A., Lecheval, V., Lopez, U., Pérez Escudero, A., Chaté, H., Sire, C., & Theraulaz, G.** (2018). Disentangling and modeling interactions in fish with burst-and-coast swimming reveal distinct alignment and attraction behaviors. *PLOS Computational Biology*, 14(1), e1005933. [doi:10.1371/journal.pcbi.1005933](https://doi.org/10.1371/journal.pcbi.1005933)
4. **Couzin, I. D., Krause, J., James, R., Ruxton, G. D., & Franks, N. R.** (2002). Collective memory and spatial sorting in animal groups. *Journal of Theoretical Biology*, 218(1), 1–11. [doi:10.1006/jtbi.2002.3065](https://doi.org/10.1006/jtbi.2002.3065)
5. **Faustino, A. I., Tacão-Monteiro, A., & Oliveira, R. F.** (2017). Mechanisms of social buffering of fear in zebrafish. *Scientific Reports*, 7, 44329. [doi:10.1038/srep44329](https://doi.org/10.1038/srep44329)
6. **Hall, D., & Suboski, M. D.** (1995). Visual and olfactory stimuli in learned release of alarm reactions by zebra danio fish (*Brachydanio rerio*). *Neurobiology of Learning and Memory*, 63(3), 229–240. [doi:10.1006/nlme.1995.1027](https://doi.org/10.1006/nlme.1995.1027)
7. **Harpaz, R., Aspiras, A. C., Chambule, S., Tseng, S., Bind, M.-A., Engert, F., Fishman, M. C., & Bahl, A.** (2021). Collective behavior emerges from genetically controlled simple behavioral motifs in zebrafish. *Science Advances*, 7(41), eabi7460. [doi:10.1126/sciadv.abi7460](https://doi.org/10.1126/sciadv.abi7460)
8. **Herbert-Read, J. E., Buhl, C., Hu, F., Ward, A. J. W., & Sumpter, D. J. T.** (2015). Initiation and spread of escape waves within animal groups. *Royal Society Open Science*, 2(4), 140355. [doi:10.1098/rsos.140355](https://doi.org/10.1098/rsos.140355)
9. **Kalueff, A. V., Gebhardt, M., Stewart, A. M., et al.** (2013). Towards a comprehensive catalog of zebrafish behavior 1.0 and beyond. *Zebrafish*, 10(1), 70–86. [doi:10.1089/zeb.2012.0861](https://doi.org/10.1089/zeb.2012.0861)
10. **Mathuru, A. S., Kibat, C., Cheong, W. F., Shui, G., Wenk, M. R., Friedrich, R. W., & Jesuthasan, S.** (2012). Chondroitin fragments are odorants that trigger fear behavior in fish. *Current Biology*, 22(6), 538–544. [doi:10.1016/j.cub.2012.01.061](https://doi.org/10.1016/j.cub.2012.01.061)
11. **Miller, N., & Gerlai, R.** (2012). From schooling to shoaling: patterns of collective motion in zebrafish (*Danio rerio*). *PLOS ONE*, 7(11), e48865. [doi:10.1371/journal.pone.0048865](https://doi.org/10.1371/journal.pone.0048865)
12. **Pérez-Manrique, A., & Gomila, A.** (2022). Emotional contagion in nonhuman animals: A review. *WIREs Cognitive Science*, 13(1), e1560. [doi:10.1002/wcs.1560](https://doi.org/10.1002/wcs.1560)
13. **Poel, W., Daniels, B. C., Sosna, M. M. G., Twomey, C. R., Leblanc, S. P., Couzin, I. D., & Romanczuk, P.** (2022). Subcritical escape waves in schooling fish. *Science Advances*, 8(25), eabm6385. [doi:10.1126/sciadv.abm6385](https://doi.org/10.1126/sciadv.abm6385)
14. **Rosenthal, S. B., Twomey, C. R., Hartnett, A. T., Wu, H. S., & Couzin, I. D.** (2015). Revealing the hidden networks of interaction in mobile animal groups allows prediction of complex behavioral contagion. *PNAS*, 112(15), 4690–4695. [doi:10.1073/pnas.1420068112](https://doi.org/10.1073/pnas.1420068112)
15. **Silva, P. F., Garcia de Leaniz, C., & Luchiari, A. C.** (2019). Fear contagion in zebrafish: a behaviour affected by familiarity. *Animal Behaviour*, 153, 95–103. [doi:10.1016/j.anbehav.2019.05.004](https://doi.org/10.1016/j.anbehav.2019.05.004)
16. **Sosna, M. M. G., Twomey, C. R., Bak-Coleman, J., Poel, W., Daniels, B. C., Romanczuk, P., & Couzin, I. D.** (2019). Individual and collective encoding of risk in animal groups. *PNAS*, 116(41), 20556–20561. [doi:10.1073/pnas.1905585116](https://doi.org/10.1073/pnas.1905585116)
17. **Speedie, N., & Gerlai, R.** (2008). Alarm substance induced behavioral responses in zebrafish (*Danio rerio*). *Behavioural Brain Research*, 188(1), 168–177. [doi:10.1016/j.bbr.2007.10.031](https://doi.org/10.1016/j.bbr.2007.10.031)
18. **Strandburg-Peshkin, A., Twomey, C. R., Bode, N. W. F., et al.** (2013). Visual sensory networks and effective information transfer in mobile animal groups. *Current Biology*, 23(17), R709–R711. [doi:10.1016/j.cub.2013.07.059](https://doi.org/10.1016/j.cub.2013.07.059)
19. **Suboski, M. D., Bain, S., Carty, A. E., McQuoid, L. M., Seelen, M. I., & Seifert, M.** (1990). Alarm reaction in acquisition and social transmission of simulated-predator recognition by zebra danio fish (*Brachydanio rerio*). *Journal of Comparative Psychology*, 104(1), 101–112. [doi:10.1037/0735-7036.104.1.101](https://doi.org/10.1037/0735-7036.104.1.101)
20. **von Frisch, K.** (1938). Zur Psychologie des Fisch-Schwarmes. *Naturwissenschaften*, 26(37), 601–606. [doi:10.1007/BF01590598](https://doi.org/10.1007/BF01590598)
21. **von Frisch, K.** (1941). Über einen Schreckstoff der Fischhaut und seine biologische Bedeutung. *Zeitschrift für vergleichende Physiologie*, 29, 46–145.

*(See [`docs/literature.html`](docs/literature.html) for the full 24-paper bibliography.)*

---

## 18. Citation

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{fearflow_2026,
  author  = {Shrayansh},
  title   = {FearFlow: Multilevel Agent-Based Model of Socially Transmitted Alarm and Collective Behaviour in Zebrafish (Danio rerio)},
  version = {2.0.0},
  year    = {2026},
  url     = {https://github.com/tshrayansh/FearFlow},
  license = {MIT}
}
```

---

## 19. Licence & Contributions

Distributed under the **MIT License** (see [`LICENSE`](LICENSE)). Pull requests and issue reports should maintain paired CRN reproducibility and pass `pytest -v`.
