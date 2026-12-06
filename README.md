# Context-Dependent Decision Making: Reduced Attractor Model Inspired by Mante et al. (2013)

> **Status:** In Progress.

---

## 1. Overview

This project investigates the dynamical mechanisms of context-dependent evidence accumulation described in **Mante et al. (2013)**. 

Currently implemented is an analytical **two-population rate attractor model** (Wong & Wang, 2006; Wilson & Cowan, 1972) to study decision attractors, nullclines, and symmetry breaking in 2D phase space.

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    A("<div style='width: 200px;'><b>1. task.py</b><br>Generate batches of trials: pairs of motion and colour evidence streams inputs along with contexts.</div>")
    B("<div style='width: 200px;'><b>2. dynamics.py</b><br>Two Population Attractor: based on competition dynamics between Choice 1 [<i>r</i><sub>1</sub>] and Choice 2 [<i>r</i><sub>2</sub>] provides trajectories of evidence integration.</div>")
    C("<div style='width: 200px;'><b>3. plot_utils.py</b><br>Computes nullclines and plots 2D phase portraits.</div>")
    A-->B-->C

    classDef task fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef dyn fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    classDef viz fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95;

    class A task;
    class B dyn;
    class C viz;

    linkStyle default stroke:#64748b,stroke-width:3px;
```


## 3. Mathematical Formulae

Two competing populations dynamics:

$$\tau \frac{dr_1}{dt} = -r_1 + \phi(I_1), \qquad \tau \frac{dr_2}{dt} = -r_2 + \phi(I_2)$$

where $\phi(x) = \max(0, \tanh(x))$ enforces biological non-negativity and maximum firing rate saturation of 1.

The total synaptic currents ($I_1, I_2$) combine self-excitation, cross-inhibition, background current, and push-pull sensory drive:

$$I_1 = w_{\text{self}} r_1 - w_{\text{cross}} r_2 + I_{\text{back}} + d$$
$$I_2 = w_{\text{self}} r_2 - w_{\text{cross}} r_1 + I_{\text{back}} - d$$

 $drive, d = k_{\text{in}} \left[(c_m + g_{\text{off}} c_c) u_m + (c_c + g_{\text{off}} c_m) u_c\right]$
and g is the factor by which irrelevant contextual evidence seeps in.


Integration is performed using the **Euler–Maruyama scheme** with internal sub-stepping ($\Delta t_{\text{sub}} = 1\text{ ms}$, $N_{\text{sub}} = 10$ steps per $10\text{ ms}$ input bin):

$$r_i(t + \Delta t) = \max\left(0,\, r_i(t) + \frac{dr_i}{dt}\Delta t + \sigma_{\text{noise}}\sqrt{\Delta t}\,\xi\right), \quad \xi \sim \mathcal{N}(0, 1)$$

---

## 4. Parameters and Design Decisions

### Task Parameters (`task.py`)

| Parameter | Value | Description & Rationale |
|---|---|---|
| `trial_duration` | `750.0 ms` | Stimulus duration. |
| `dt` | `10.0 ms` | Gives 75 discrete time bins. |
| `sensory_noise_std` | `0.15` | Gaussian white noise added to evidence streams. |
| Coherences | 6 motion, 6 colour | Mante et al. (2013) from Figure 1. |

### Dynamical Model Parameters (`dynamics.py`)

| Parameter | Value | Description & Rationale |
|---|---|---|
| `tau` ($\tau$) | `10.0 ms` | Synaptic integration time constant (Mante et al. Supp. Sec 7.2). |
| `w_self` | `1.2` | Recurrent self-excitation.  |
| `w_cross` | `1.5` | Cross population inhibition. ($w_corss > w_self$) to guarantee "winner-take-all". |
| `i_back` ($I_0$) | `0.1` | Baseline membrane current. |
| `k_in` | `0.5` | Evidence coupling gain factor, i.e. the impact the evidence has. |
| `noise_std` | `0.02` | Trial to trial variability. |
| `decision_thresh` | `0.7` | Firing rate threshold determining decision has been made. |
| `g_off` | `0.2` | Factor by which irrelevant contextual evidence seeps in. |
| `n_sub` | `10` | 1 ms sub-steps ($\Delta t / \tau = 0.1$) - for euler-maruyama step integration. |

---

## 5. Results: Phase Portraits & Bifurcation Analysis

![Phase Portrait Comparison](figures/phase_portrait_comparison.png)

***Figure 1: 2D Phase portraits of competing decision pools ($`r_1`$ vs. $`r_2`$)**. <br>
**Left:** Un-biased input ($`u = 0.00`$) exhibiting symmetric bistability. <br>
**Right:** Biased input ($`u = +0.25`$) exhibiting asymmetric selection. Blue/Red curves: $`r_1`$ and $`r_2`$ nullclines. Black dots: stable attractors. White dot: saddle point. Dashed grey: decision threshold ($`0.7`$). Traces: trials starting at purple baseline $`(0.1, 0.1)`$.*

---

## 6. Quick Start

```bash
# Clone and setup environment
git clone https://github.com/R-eya/NeuroRecurrent-Edge.git
cd NeuroRecurrent-Edge
pip install -r requirements.txt

Generate phase portrait comparison figure:
python plot_utils.py
```

---

## 7. Next Steps (Roadmap)

- [ ] Train a full 100-neuron continuous-time RNN on `task.py` batches using PyTorch.
- [ ] Implement Targeted Dimensionality Reduction (dPCA) to extract Choice, Motion, and Colour axes.
- [ ] Recover fixed points and verify the presence of a line attractor in the trained network.
- [ ] Deploy the 2-variable real-time simulation to a Raspberry Pi Pico with an OLED display to show evidence integration in real-time.

---

## References

1. **Mante, V., Sussillo, D., Shenoy, K. V., & Newsome, W. T. (2013).** Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503(7474), 78–84.
2. **Wong, K. F., & Wang, X. J. (2006).** A recurrent network mechanism of multisensory decision-making. *Journal of Neuroscience*, 26(4), 1314–1328.
3. **Wilson, H. R., & Cowan, J. D. (1972).** Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.
