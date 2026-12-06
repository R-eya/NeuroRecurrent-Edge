# NeuroRecurrent-Edge
Context-dependent attractor dynamics and neural population gating from Mante et al. (2013) on embedded hardware.

# Context-Dependent Decision Making: a Two-Population Attractor Model Inspired by Mante et al. (2013)

> **Status: work in progress.** The task generator, a two-population attractor simulator and phase-portrait tools are in place. The model is a deliberately simplified stand-in for the trained recurrent network in the paper and does **not** yet reproduce its central mechanism (see [Limitations](#limitations-and-known-issues)).

## Contents

1. [Overview](#overview)
2. [Background: Mante et al. (2013)](#background-mante-et-al-2013)
3. [How this project differs from the paper](#how-this-project-differs-from-the-paper)
4. [Pipeline](#pipeline)
5. [Repository structure](#repository-structure)
6. [Installation and quick start](#installation-and-quick-start)
7. [The model](#the-model)
8. [Parameters and reasoning](#parameters-and-reasoning)
9. [Results so far](#results-so-far)
10. [Limitations and known issues](#limitations-and-known-issues)
11. [Roadmap](#roadmap)
12. [Reference](#reference)

---

## Overview

This project builds, step by step, a computational version of the context-dependent selection and integration task from Mante, Sussillo, Shenoy & Newsome (2013). It currently provides:

- **`task.py`**: a synthetic generator for the 72-condition motion/colour task (noisy evidence streams plus one-hot context cues).
- **`dynamics.py`**: a two-population (one unit per choice) rate model with mutual inhibition, integrated with Euler–Maruyama and a threshold decision rule.
- **`plot_utils.py`**: phase-plane tools (vector field, nullclines, fixed points with stability) and a figure comparing an ambiguous with a biased input.

The two-unit model is a reduced system that is easy to analyse analytically. It is a stepping stone towards the paper's 100-unit trained RNN, not a replication of it.

## Background: Mante et al. (2013)

Two macaques saw a random-dot stimulus with two independent features, motion direction and colour. A contextual cue (fixation-point shape) told them which feature to report, so identical stimuli demanded different choices in the two contexts. Recordings in prefrontal cortex (around the frontal eye field) showed that:

- the **irrelevant** feature is still represented as strongly as the relevant one, so it is not filtered out before the integration stage (no "early selection");
- the population moves along a fixed **choice axis** as evidence is integrated, while momentary motion and colour evidence push it along separate axes.

The authors trained a recurrent network (N = 100 tanh units, τ = 10 ms, four inputs: motion, colour, motion-context, colour-context) and reverse-engineered it. Selection is implemented **by the recurrent dynamics**: each context has an approximate **line attractor** (the integrator) and a context-dependent **selection vector** (the left zero-eigenvector) that is aligned with the relevant input and orthogonal to the irrelevant one. The same input can therefore move the state along the attractor in one context and be ignored in the other.

## How this project differs from the paper

| Aspect | Mante et al. (2013) | This project (current state) |
|---|---|---|
| Network | 100 fully recurrent tanh units, trained (Hessian-free optimisation) | 2 rate units (one per choice), hand-set weights, no training |
| Nonlinearity | tanh | rectified tanh, `max(0, tanh(x))` |
| Inputs | 4 channels through learned input weights | same 4 channels in the task tensor; context acts as a fixed **gain** on the sensory channels |
| Selection mechanism | recurrent dynamics (line attractor plus selection vector), no input gating | input gain `g_off` on the irrelevant stream, i.e. partial **early selection** |
| Integration | slow, near-perfect integration over the 750 ms stimulus | fast winner-take-all decision (unstable mode time constant of roughly 6 ms) |
| Read-out | linear read-out at the end of the 750 ms, target ±1 | first crossing of `decision_thresh` (reaction-time style), otherwise the larger final rate |
| Time step | Euler, Δt = 1 ms | 1 ms sub-steps inside 10 ms input bins |
| Analysis | fixed-point and linearisation analysis of the trained RNN, targeted dimensionality reduction | phase portraits and fixed points of the reduced 2-D system |

## Pipeline

```mermaid
flowchart TD
    subgraph TASK["task.py"]
        A["TrialConfig<br/>750 ms, dt = 10 ms, sensory noise 0.15"] --> B["ManteTaskGenerator.generate_batch<br/>6 motion × 6 colour × 2 contexts = 72 conditions"]
        B --> C["TrialBatch<br/>inputs: B × 75 × 4 = u_m, u_c, ctx_m, ctx_c<br/>targets: B values of +1 or -1"]
    end

    subgraph DYN["dynamics.py"]
        D["AttractorConfig<br/>tau, w_self, w_cross, i_back, k_in, g_off, noise_std, decision_thresh"]
        E["simulate_from_batch"]
        F["simulate_trial<br/>loop over 10 ms input bins"]
        G["step_euler_maruyama<br/>10 sub-steps of 1 ms per bin"]
        H["derivative<br/>context-gated drive, rectified tanh"]
        I{"r1 or r2 at or above<br/>decision_thresh?"}
        J["SimulationResult<br/>r1, r2, choice, reaction time"]
        E --> F
        F -->|"for each bin"| G
        G -->|"drift"| H
        G -->|"after 10 sub-steps"| I
        I -->|"no: next bin"| F
        I -->|"yes: stop"| J
        D --> H
    end

    subgraph VIS["plot_utils.py"]
        K["PhasePortraitVisualiser"]
        L["compute_nullclines<br/>analytic, from dynamics.py"]
        M["find_fixed_points<br/>scipy root plus numerical Jacobian"]
        N["plot_bifurcation_comparison<br/>figures/phase_portrait_comparison.png"]
        K --> L --> N
        K --> M --> N
    end

    C --> E
    D --> K
    J -.->|"trajectories overlaid"| N
```

The figure script does not use `task.py`. It calls `simulate_trial` directly with a constant one-dimensional input `u`, which takes the `ctx=None` branch of `derivative` (no context channels).

## Repository structure

```text
.
├── task.py                 # TrialConfig, TrialBatch, ManteTaskGenerator
├── dynamics.py             # AttractorConfig, TwoPopulationAttractor, SimulationResult
├── plot_utils.py           # PhasePortraitVisualiser (phase planes, fixed points, figure)
├── figures/
│   └── phase_portrait_comparison.png
└── README.md
```

## Installation and quick start

Requires **Python 3.10 or newer** (the code uses `float | np.ndarray` annotations) and:

```bash
pip install numpy scipy matplotlib torch
```

Regenerate the figure (the `figures/` directory must exist, because `plot_utils.py` does not create it):

```bash
python plot_utils.py
```

Check the task generator:

```bash
python task.py
```

Simulate one full set of conditions through the model:

```python
import numpy as np
from task import TrialConfig, ManteTaskGenerator
from dynamics import AttractorConfig, TwoPopulationAttractor

np.random.seed(0)                                   # dynamics use NumPy's global RNG
gen = ManteTaskGenerator(TrialConfig(), seed=42)    # task noise uses torch / random seeds
batch = gen.generate_batch(batch_size=72)           # one of each of the 72 conditions

model = TwoPopulationAttractor(AttractorConfig(noise_std=0.005))
results = model.simulate_from_batch(batch)

choices = np.array([r.choice for r in results])
print("accuracy:", (choices == batch.targets.numpy()).mean())
```

## The model

Let $r_1, r_2 \ge 0$ be the rates of the populations for choice 1 and choice 2, and $\phi(x) = \max(0, \tanh x)$.

$$
\tau\,\dot r_1 = -r_1 + \phi\!\left(w_\text{self}\,r_1 - w_\text{cross}\,r_2 + I_\text{back} + d\right)
$$

$$
\tau\,\dot r_2 = -r_2 + \phi\!\left(w_\text{self}\,r_2 - w_\text{cross}\,r_1 + I_\text{back} - d\right)
$$

The input drive $d$ is antisymmetric: evidence for choice 1 excites population 1 and inhibits population 2.

- **Phase-plane analysis** (`ctx=None`): $d = k_\text{in}\,u$, with a single scalar input $u$.
- **Full task** (4 channels $u_m, u_c, c_m, c_c$): $d = k_\text{in}\left[(c_m + g\,c_c)\,u_m + (c_c + g\,c_m)\,u_c\right]$, where $g$ is `g_off`. In the motion context ($c_m = 1, c_c = 0$) this is $k_\text{in}(u_m + g\,u_c)$, so the colour stream is attenuated by $g$.

Integration uses Euler–Maruyama with $\Delta t = 1$ ms:

$$
r \leftarrow \max\!\left(0,\; r + \dot r\,\Delta t + \sigma\sqrt{\Delta t}\,\xi\right), \qquad \xi \sim \mathcal N(0, 1)
$$

The input is held constant within each 10 ms bin. A decision is registered at the first bin where either rate reaches `decision_thresh`. If none does, the choice is the population with the larger final rate (ties go to choice 2).

**Nullclines.** Setting $\dot r_1 = 0$ with $r_1 = \tanh(I_1) > 0$ gives, in the $(r_1, r_2)$ plane,

$$
r_2 = \frac{1}{w_\text{cross}}\left(w_\text{self}\,r_1 - \operatorname{artanh}(r_1) + I_\text{back} + d\right)
$$

and the $\dot r_2 = 0$ nullcline follows by symmetry with $d \to -d$. These formulas hold only where the rectifier is inactive (see limitations).

## Parameters and reasoning

Values are the `AttractorConfig` / `TrialConfig` defaults unless stated. Items marked **TODO** are hand-chosen values whose rationale still needs to be written down by the author.

### Task (`task.py`)

| Parameter | Value | Source or reasoning |
|---|---|---|
| `trial_duration` | 750 ms | Duration of the random-dot display in the experiment (Supplementary Information, section 2.2). |
| `dt` | 10 ms | Width of one input bin, giving `time_steps` = 75. **TODO:** reasoning. |
| `sensory_noise_std` | 0.15 | Gaussian noise added to each bin of each evidence stream. **TODO:** reasoning. It is not calibrated to the paper's input noise, which uses a different scale (standard deviation of about 1 per 1 ms step with offsets up to 0.1875, section 7.3). |
| Motion coherences | ±0.05, ±0.15, ±0.50 | Average coherences for monkey A (section 2.2). |
| Colour coherences | ±0.06, ±0.18, ±0.50 | Average coherences for monkey A (section 2.2). |
| Conditions | 6 × 6 × 2 = 72 | The paper also has 72 conditions, but as 36 stimuli × 2 target configurations within blocks of a single context. Here the 72 are 36 stimuli × 2 contexts. Target configuration is absorbed by defining coherence sign as evidence towards choice 1, as in sections 6.3 and 6.4. |
| `seed` | 10 (42 in `__main__`) | Seeds `torch` and `random` for task generation only. |

### Model (`dynamics.py`)

| Parameter | Value | Source or reasoning |
|---|---|---|
| `tau` | 10 ms | Neuronal time constant of the paper's network (section 7.2). |
| `w_self` | 1.2 | Recurrent self-excitation. **TODO:** reasoning. |
| `w_cross` | 1.5 | Cross-inhibition, set larger than `w_self` so that a single population wins. With these values the symmetric state is a saddle: the sum mode decays (eigenvalue −0.13 ms⁻¹) while the difference mode grows (+0.17 ms⁻¹). |
| `i_back` | 0.1 | Background current. It gives a non-zero resting rate: the symmetric fixed point sits at r ≈ 0.077, close to the starting rate of 0.1. **TODO:** confirm intent. |
| `k_in` | 0.5 | Gain from evidence to current. Coherences of 0.05 to 0.5 produce drive of 0.025 to 0.25. **TODO:** reasoning. |
| `noise_std` | 0.02 (class default), 0.005 (`plot_utils.py`) | Noise on each rate, per √ms, added after the rates are updated and not divided by `tau`. At 0.02 simulated trajectories were clamped onto the axes by the rectifier, so the figure script uses 0.005. Not matched to the paper's internal noise. |
| `decision_thresh` | 0.7 | Lies above the symmetric saddle (r ≈ 0.08) and below the choice attractors (r ≈ 0.75 to 0.85 for the inputs tested), so it is reachable. **TODO:** reasoning. |
| `g_off` | 0.1 | Gain on the irrelevant evidence stream. For reference, the paper's behavioural weights are 0.16 against 0.8, a ratio of 0.2 (section 8.2), and its early-selection simulation also uses 0.2 (section 8.1). **TODO:** reasoning for 0.1. |
| `r_init` | (0.1, 0.1) | Common start near baseline, as the paper's trajectories start from the same point in both contexts. |
| `n_sub` | 10 (`dt_sub` = 1 ms) | Matches the paper's Δt = 1 ms (section 7.2). With `dt = tau` the Euler update would collapse to `r = φ(I)`; with `dt_sub / tau = 0.1` it approximates the ODE. |

## Results so far

![Phase portraits for ambiguous and biased input](figures/phase_portrait_comparison.png)

*Phase planes of the reduced model. Left: ambiguous input, u = 0. Right: biased input (the value set in `plot_utils.py`, currently u = 0.05). Grey: vector field. Blue and red curves: the analytic nullclines for r₁ and r₂. Black dots: stable fixed points. White dots: saddles. Dashed lines: the decision threshold. Purple: the start point. Thin lines: simulated trials, blue for choice 1 and red for choice 2.*

Fixed points for the current parameters, from a numerical check (eigenvalues in ms⁻¹):

| Input u | Fixed point (r₁, r₂) | Type | Eigenvalues |
|---|---|---|---|
| 0 | (0.773, 0) | stable | −0.052, −0.100 |
| 0 | (0, 0.773) | stable | −0.052, −0.100 |
| 0 | (0.077, 0.077) | saddle | +0.168, −0.130 |
| 0.05 | (0.791, 0) | stable | −0.055, −0.100 |
| 0.05 | (0, 0.752) | stable | −0.048, −0.100 |
| 0.05 | (0.062, 0.092) | saddle | +0.168, −0.130 |

Both attractors lie on the axes, where the other population is silenced by the rectifier. A bias in `u` moves the saddle and shrinks the basin of the disfavoured choice, but does not remove it at first: at u = 0.25 the choice-2 attractor survives at (0, 0.605) with a weak stable eigenvalue of −0.024 ms⁻¹. In a coarse scan (steps of 0.01) it disappears between u ≈ 0.31 and 0.32, where the system becomes monostable. A proper bifurcation diagram over `u` is not yet produced.

## Limitations and known issues

### Scientific scope

- **The paper's mechanism is not implemented.** There is no line attractor and no selection vector. Context only rescales the inputs through `g_off`, which is the *early-selection* scheme that Mante et al. argue against (their Fig. 3b), rather than selection by recurrent dynamics.
- **No slow integration.** The unstable mode grows with a time constant of about 6 ms, so the model makes a regenerative winner-take-all decision rather than integrating over 750 ms. In a quick check with 200 trials per input and constant input (the figure setup), the mean decision time was about 92, 72 and 43 ms for u = 0, 0.05 and 0.25. Only discrete attractors exist, not a continuum of integrator states.
- **Step-like choice behaviour at the figure's noise level.** With `noise_std = 0.005` and constant input, the same check gave P(choice 1) ≈ 0.51 at u = 0 but 1.00 at u = 0.05. The graded psychometric curves of the monkeys and the paper's model are therefore not yet reproduced for this setup. The behaviour with the full 4-channel task input, which adds sensory noise, has not been characterised.
- **Reaction-time readout.** The paper reads out the network at the end of a fixed 750 ms display. This model stops at the first threshold crossing.
- **Rectified, non-negative rates and two units.** None of the paper's population-level analyses (targeted dimensionality reduction, choice/motion/colour/context axes) apply to a 2-D model.
- **Noise is not calibrated** against the paper's input and internal noise, or against the monkeys' behaviour.

### Task generator

- Trials are shuffled across both contexts. The experiment used blocks of 72 trials with a constant context.
- A batch is balanced across conditions only when `batch_size` is a multiple of 72. `shuffle=False` repeats the 72 conditions in a fixed order.
- Only monkey A's coherence levels are implemented. Monkey F used different values (section 2.2).

### Numerics and code

- **Fixed-point classification uses a heuristic tolerance** of 0.05 ms⁻¹ in `find_fixed_points`. A fixed point close to the rectifier's kink can have a numerically averaged Jacobian, and in a scan near u ≈ 0.26 to 0.31 a point at about (0, 0.156) was reported as stable even though a saddle is expected there. Treat labels near the boundaries with caution.
- The search uses three hard-coded initial guesses and can miss fixed points.
- **Nullclines ignore the rectifier.** The analytic curves are valid only where the rates are positive and are drawn for r between 0.01 and 0.95. Where one rate is clamped to zero, the true nullcline is that axis, so axis attractors do not appear at an intersection of the plotted curves.
- **`SimulationResult.time` can be longer than `r1` and `r2`.** `time` always has `n_steps` entries, but the loop breaks at the first threshold crossing. `r1` and `r2` are Python lists although annotated as arrays.
- `simulate_trial` updates `n_steps - 1` bins, so a 75-bin trial integrates 740 ms.
- The dynamics use NumPy's global random state, which is not seeded by the task seed, so simulations are not reproducible unless `np.random.seed` is called.
- `plot_phase_portrait` requires an `ax` argument although it is annotated optional, and returns `(fig, ax)` although annotated `Figure`. The start point (0.1, 0.1) is hard-coded in the plot rather than read from `r_init`.
- There are no automated tests and no pinned dependency versions.

## Roadmap

*Suggested next steps drawn from the gaps above; edit to match your plans.*

- [ ] Reproduce graded psychometric curves for relevant and irrelevant evidence (paper Fig. 1c–f and Extended Data Fig. 2) by tuning noise, `k_in` and `g_off`.
- [ ] Bifurcation diagram over `u`, with robust fixed-point classification.
- [ ] Make decisions time-dependent: add an integrator or tune towards a slow, near-marginal mode.
- [ ] Train a recurrent network on the generated batches with context supplied as input channels, and compare its solution with the paper (fixed points, line attractor, selection vector).
- [ ] Population analysis of simulated trajectories (the task metadata is already labelled for condition-wise grouping).
- [ ] Unit tests, seeded reproducibility, `requirements.txt`.

## Reference

Mante, V., Sussillo, D., Shenoy, K. V. & Newsome, W. T. (2013). Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503, 78–84. https://doi.org/10.1038/nature12742

Section numbers above refer to the paper's Supplementary Information.

---

**Author:** [your name] · **Licence:** [choose a licence]

