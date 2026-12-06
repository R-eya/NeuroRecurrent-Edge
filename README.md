# Context-Dependent Decision Making: Reduced Attractor Model Inspired by Mante et al. (2013)

> **Status:** Milestone 1 complete. Implements a synthetic Mante task generator, a 2-population continuous rate model with mutual cross-inhibition, and 2D phase-plane bifurcation visualisations.

---

## 1. Overview & Research Motivation

This project investigates the dynamical mechanisms of context-dependent evidence accumulation described by **Mante, Sussillo, Shenoy & Newsome (2013)**. 

Before training a 100-neuron recurrent neural network (RNN), this repository implements an analytical **two-population rate attractor model** (Wong & Wang, 2006; Wilson & Cowan, 1972) to study decision attractors, nullclines, and symmetry breaking in 2D phase space.

!!Explain {why you chose to build this project, your personal research interest in computational neuroscience/dynamical systems, and why building a reduced 2D model is an important analytical stepping stone before training a high-dimensional 100-neuron RNN}!!

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    A["<b>1. task.py</b><br/>Synthesises 72 Mante conditions<br/>(B × 75 × 4 tensor)"] 
    --> B["<b>2. dynamics.py</b><br/>2-Population rate model<br/>(Euler–Maruyama integration)"]
    --> C["<b>3. plot_utils.py</b><br/>Phase portraits & nullclines<br/>(Bifurcation analysis)"]
    --> D["<b>Figure</b><br/>phase_portrait_comparison.png"]
```

1. **`task.py`**: Generates synthetic visual trials with simultaneous motion and colour evidence streams plus tonic context flags.
2. **`dynamics.py`**: Simulates competition between Choice 1 ($r_1$) and Choice 2 ($r_2$) decision pools using stochastic differential equations.
3. **`plot_utils.py`**: Computes analytical nullclines, classifies fixed-point stability using numerical Jacobians, and renders 2D phase portraits.

---

## 3. Mathematical Formulation

The two competing populations evolve according to coupled nonlinear rate equations:

$$\tau \frac{dr_1}{dt} = -r_1 + \phi(I_1), \qquad \tau \frac{dr_2}{dt} = -r_2 + \phi(I_2)$$

where $\phi(x) = \max(0, \tanh(x))$ enforces biological non-negativity and maximum firing rate saturation.

The total synaptic currents ($I_1, I_2$) combine recurrent self-excitation, mutual cross-inhibition, tonic background current, and push-pull sensory drive:

$$I_1 = w_{\text{self}} r_1 - w_{\text{cross}} r_2 + I_{\text{back}} + d$$
$$I_2 = w_{\text{self}} r_2 - w_{\text{cross}} r_1 + I_{\text{back}} - d$$

- **Phase-Plane Analysis (`ctx=None`):** $d = k_{\text{in}} \cdot u$ (where $u$ is scalar sensory evidence).
- **Full Task Simulation:** $d = k_{\text{in}} \left[(c_m + g_{\text{off}} c_c) u_m + (c_c + g_{\text{off}} c_m) u_c\right]$.

Integration is performed using the **Euler–Maruyama scheme** with internal sub-stepping ($\Delta t_{\text{sub}} = 1\text{ ms}$, $N_{\text{sub}} = 10$ steps per $10\text{ ms}$ input bin):

$$r_i(t + \Delta t) = \max\left(0,\, r_i(t) + \frac{dr_i}{dt}\Delta t + \sigma_{\text{noise}}\sqrt{\Delta t}\,\xi\right), \quad \xi \sim \mathcal{N}(0, 1)$$

---

## 4. Parameters and Design Decisions

### Task Parameters (`task.py`)

| Parameter | Value | Description & Rationale |
|---|---|---|
| `trial_duration` | `750.0 ms` | Stimulus duration matching primate experiments (Mante et al. Supp. Sec 2.2). |
| `dt` | `10.0 ms` | Sensory input bin width ($N = 75$ bins per trial). !!Explain {why a 10 ms bin width was chosen for sensory discretization}!! |
| `sensory_noise_std` | `0.15` | Gaussian white noise added to evidence streams. !!Explain {how this noise represents sensory encoding variability}!! |
| Coherences | 6 motion, 6 colour | Calibrated monkey A levels: motion $\pm(0.05, 0.15, 0.50)$, colour $\pm(0.06, 0.18, 0.50)$. |
| Conditions | `72` | 6 motion $\times$ 6 colour $\times$ 2 contexts. Generated without replacement in shuffled blocks. |

### Dynamical Model Parameters (`dynamics.py`)

| Parameter | Value | Description & Rationale |
|---|---|---|
| `tau` ($\tau$) | `10.0 ms` | Synaptic integration time constant (Mante et al. Supp. Sec 7.2). |
| `w_self` | `1.2` | Recurrent self-excitation. !!Explain {why local positive feedback is needed for working memory and attractor formation}!! |
| `w_cross` | `1.5` | Mutual cross-inhibition. Must exceed `w_self` ($1.5 > 1.2$) to guarantee winner-take-all bistability. !!Explain {the mathematical bifurcation proof: why w_cross > w_self prevents runaway excitation}!! |
| `i_back` ($I_0$) | `0.1` | Baseline tonic current. Sets resting baseline ($r_0 \approx 0.10$). !!Explain {how this connects to pre-stimulus baseline rates in Mante et al. Figure 2}!! |
| `k_in` | `0.5` | Evidence coupling gain factor. !!Explain {how this scales sensory input into the dynamic range of recurrent currents}!! |
| `noise_std` | `0.02` (sim) / `0.005` (plot) | Internal diffusion noise driving stochastic trial-to-trial variability. |
| `decision_thresh` | `0.7` | Firing rate threshold determining decision commitment. !!Explain {why 0.7 was selected relative to the saddle point and the attractors}!! |
| `g_off` | `0.2` | Attenuation gain on the irrelevant sensory channel. !!Explain {why this stands as an early-selection approximation before full RNN training}!! |
| `n_sub` | `10` | 1 ms sub-steps ($\Delta t / \tau = 0.1$) ensuring numerical stability during Euler integration. |

---

## 5. Results: Phase Portraits & Bifurcation Analysis

![Phase Portrait Comparison](figures/phase_portrait_comparison.png)

*Figure 1: 2D Phase portraits of competing decision pools ($r_1$ vs. $r_2$). **Left:** Ambiguous input ($u = 0.00$) exhibiting symmetric bistability. **Right:** Biased input ($u = +0.25$) exhibiting asymmetric basin selection. Blue/Red curves: $r_1$ and $r_2$ nullclines. Black dots: stable attractors. White dot: saddle point separatrix. Dashed grey: decision threshold ($0.7$). Traces: sample stochastic trials starting at purple baseline $(0.1, 0.1)$.*

!!Explain {detailed interpretation of Figure 1: explain the symmetry breaking in the left panel, how internal diffusion noise determines choices when evidence is zero, and how sensory evidence tilts the vector field in the right panel to guarantee 100% accuracy}!!

---

## 6. How This Project Relates to Mante et al. (2013)

| Feature | Mante et al. (2013) Paper | This Milestone (Reduced 2-Variable Model) |
|---|---|---|
| **Architecture** | 100 recurrent nonlinear $\tanh$ units trained with Hessian-free optimization | 2 analytical population rate units with hand-tuned competitive weights |
| **Gating Mechanism** | Recurrent selection vector ($\mathbf{l}_0$) orthogonal to irrelevant input subspace | Parametric input attenuation ($g_{\text{off}}$) |
| **Evidence Integration** | Line attractor dynamics integrating evidence over 750 ms | Bistable point attractors with threshold-crossing readout |
| **Dimensionality** | 100D state space reduced via Targeted Dimensionality Reduction (dPCA) | Native 2D phase plane analysed via exact nullclines and Jacobian |

!!Explain {briefly reflect on the difference between early selection (input filtering) vs. late selection via recurrent dynamics, referencing Mante et al. Fig 3 and Fig 5}!!

---

## 7. Quick Start

```bash
# Clone and setup environment
git clone https://github.com/[your-username]/[your-repo].git
cd [your-repo]
pip install numpy scipy matplotlib torch

# 1. Test task generator (72 conditions)
python task.py

# 2. Run numerical attractor simulations
python dynamics.py

# 3. Regenerate phase portrait comparison figure
python plot_utils.py
```

---

## 8. Next Steps (Roadmap)

- [ ] Train a full 100-neuron continuous-time RNN on `task.py` batches using PyTorch.
- [ ] Implement Targeted Dimensionality Reduction (dPCA) to extract Choice, Motion, and Colour axes.
- [ ] Recover fixed points and verify the presence of a line attractor in the trained network.
- [ ] Deploy the 2-variable real-time simulation to a Raspberry Pi Pico with an OLED display.

---

## References

1. **Mante, V., Sussillo, D., Shenoy, K. V., & Newsome, W. T. (2013).** Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503(7474), 78–84.
2. **Wong, K. F., & Wang, X. J. (2006).** A recurrent network mechanism of multisensory decision-making. *Journal of Neuroscience*, 26(4), 1314–1328.
3. **Wilson, H. R., & Cowan, J. D. (1972).** Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.
