# Context-Dependent Decision Making: Reduced Attractor Model Inspired by Mante et al. (2013)

> **Status:** In Progress.

---

## ⚖️ Overview 

This project investigates the dynamical mechanisms of context-dependent evidence accumulation described in **Mante et al. (2013)**. 

Currently implemented is:
1. An analytical **two-population rate attractor model** (Wong & Wang, 2006; Wilson & Cowan, 1972) to study decision attractors, nullclines, and symmetry breaking in 2D phase space.
2. A **100-neuron continuous-time PyTorch RNN** (`rnn_model.py`) trained on context-dependent evidence accumulation batches to reproduce the psychometric gating observed in prefrontal cortex.
---

## 🔀 Pipeline 

```mermaid
flowchart LR
    A("<div style='width: 200px;'><b>1. task.py</b><br>Generate batches of trials: pairs of motion and colour evidence streams inputs along with contexts.</div>")
    B("<div style='width: 200px;'><b>2. dynamics.py</b><br>Two Population Attractor: based on competition dynamics between Choice 1 [<i>r</i><sub>1</sub>] and Choice 2 [<i>r</i><sub>2</sub>] provides trajectories of evidence integration.</div>")
    C("<div style='width: 200px;'><b>3. plot_utils.py</b><br>Computes nullclines and plots 2D phase portraits.</div>")
    D("<div style='width: 200px;'><b>4. rnn_model.py</b><br>Trains a 100-neuron continuous-time RNN with Adam & cosine annealing, saves weights, and plots training/psychometric curves.</div>")
    A-->B-->C
    A-->D

    classDef task fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a;
    classDef dyn fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d;
    classDef viz fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95;
    classDef rnn fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d;

    class A task;
    class B dyn;
    class C viz;
    class D rnn;

    linkStyle default stroke:#64748b,stroke-width:3px;
```
---

## 📊 Results

![Phase Portrait Comparison](figures/phase_portrait_comparison.png)

**Figure 1:** 2D Phase portraits of competing decision pools ($`r_1`$ vs. $`r_2`$). <br>
**Left:** Un-biased input ($`u = 0.00`$) exhibiting symmetric bistability. <br>
**Right:** Biased input exhibiting asymmetric selection. Blue/Red curves: $`r_1`$ and $`r_2`$ nullclines. Black dots: stable attractors. White dot: saddle point. Dashed grey: decision threshold ($`0.7`$). Traces: trials starting at purple baseline $`(0.1, 0.1)`$.*

### Training Performance

![Training loss and choice accuracy over training](figures/rnn_training_curve.png)

**Figure 2:** Training loss and choice accuracy over training <br>
*Left: total training loss (MSE plus L2 penalty) per epoch. Right: choice accuracy on each freshly generated batch of 72 trials.* The loss drops steeply from about 0.5 to near 0.01 within the first ~150 epochs, and accuracy rises from chance to around 95% by epoch 100. The remaining jitter reflects the noisy, per-batch nature of the metrics and the injected neural noise, not a failure to converge. Accuracy settles at or near 100% for most of the second half of training, indicating the network has learned to integrate the cued modality while ignoring the other.

### Psychometric Curves

![Psychometric curves for motion and colour contexts](figures/rnn_psychometric_curves.png)

**Figure 3:** Psychometric curves for motion and colour contexts <br>
*Probability of choosing +1 as a function of signed coherence, for the relevant (solid blue) and irrelevant (dashed red) modality in each context.* In both contexts the relevant modality produces a sharp, almost step-like sigmoid that crosses 0.5 at zero coherence, so the network makes near-deterministic choices even at weak evidence. The irrelevant modality stays flat at roughly 0.5 across its full coherence range, with only a small deviation (about 0.52 at coherence 0.18 in the motion context). This is the context-dependent gating reported by Mante et al. (2013): the network routes only the cued stimulus into its decision.

---
---

## Mathematical Formulae

### 1. Reduced Two-Population Attractor (`dynamics.py`)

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

### 2. Continuous-Time RNN (`rnn_model.py`)

The recurrent network evolves membrane currents $\mathbf{x} \in \mathbb{R}^N$ with firing rates $\mathbf{r} = \tanh(\mathbf{x})$ and a linear scalar readout $z$:

$$\tau \frac{d\mathbf{x}}{dt} = -\mathbf{x} + J\mathbf{r} + B\mathbf{u} + \mathbf{c}_x, \qquad z(t) = \mathbf{w}^\top \mathbf{r}(t) + c_z$$

Integrated via **Euler–Maruyama** with internal sub-stepping ($\Delta t_{\text{sub}} = \Delta t / N_{\text{sub}} = 2\text{ ms}$, $\alpha = \Delta t_{\text{sub}} / \tau = 0.2$):

$$\mathbf{x}(t + \Delta t_{\text{sub}}) = \mathbf{x}(t) + \Delta t_{\text{sub}} \frac{d\mathbf{x}}{dt} + \sigma_{\text{noise}}\sqrt{\alpha}\,\boldsymbol{\xi}, \quad \boldsymbol{\xi} \sim \mathcal{N}(0, I)$$

**Loss function:**

$$\mathcal{L} = \frac{1}{2}\left(\text{MSE}(z_0, 0) + \text{MSE}(z_T, y)\right) + \lambda \left(\Vert{}J\Vert{}_F^2 + \Vert{}B\Vert{}_F^2\right)$$

where $z_0$ is anchored to `0` at trial start, $z_T$ is trained against target $y \in \{-1, +1\}$ at the final time step, and $\lambda$ is the L2 weight penalty.

---

## Parameters and Decisions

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

### Continuous-Time RNN Parameters (`rnn_model.py`)

| Parameter | Value | Description & Rationale |
|---|---|---|
| `n_neurons` | `100` | Number of recurrent units ($N$). |
| `n_inputs` | `4` | Input channels (motion, colour, and 2 context cues). |
| `tau` ($\tau$) | `10.0 ms` | Synaptic integration time constant. |
| `dt` | `10.0 ms` | External input bin size. |
| `n_sub` | `5` | 2 ms internal sub-steps ($\alpha = \Delta t_{\text{sub}} / \tau = 0.2$). |
| `noise_std` | `0.1` | Recurrent neural noise scale. |
| `lr` | `1e-3` | Initial Adam learning rate (cosine annealed to `1e-4`). |
| `n_epochs` | `1000` | Total training epochs. |
| `batch_size` | `72` | Freshly generated trials per epoch. |
| `grad_clip` | `1.0` | Max gradient norm for stability. |
| `l2_reg` ($\lambda$) | `1e-5` | L2 regularization weight on $J$ and $B$. |
| `seed` | `42` | Random seed for reproducibility. |

---

## ⚡ Quick Start

```bash
# Clone and setup environment
git clone https://github.com/R-eya/NeuroRecurrent-Edge.git
cd NeuroRecurrent-Edge
pip install -r requirements.txt

Generate phase portrait comparison figure:
python plot_utils.py

# Train the 100-neuron RNN, save checkpoints/rnn.pt, and generate Figures 2 & 3
python rnn_model.py
```

---

## ⏭️ Next Steps

- [x] Train a full 100-neuron continuous-time RNN on `task.py` batches using PyTorch.
- [ ] Implement Targeted Dimensionality Reduction (dPCA) to extract Choice, Motion, and Colour axes.
- [ ] Recover fixed points and verify the presence of a line attractor in the trained network.
- [ ] Deploy the 2-variable real-time simulation to a Raspberry Pi Pico with an OLED display to show evidence integration in real-time.

---

## References

1. **Mante, V., Sussillo, D., Shenoy, K. V., & Newsome, W. T. (2013).** Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503(7474), 78–84.
2. **Wong, K. F., & Wang, X. J. (2006).** A recurrent network mechanism of multisensory decision-making. *Journal of Neuroscience*, 26(4), 1314–1328.
3. **Wilson, H. R., & Cowan, J. D. (1972).** Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.
