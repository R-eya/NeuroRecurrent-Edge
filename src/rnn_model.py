from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from task import ManteTaskGenerator, TrialBatch, TrialConfig


@dataclass(frozen=True)
class RNNConfig:
    n_neurons: int = 100
    n_inputs: int = 4 # context channels
    tau: float = 10.0 # in ms
    dt: float = 10.0 # gonna use 10 internal substeps
    n_sub: int = 5
    noise_std: float = 0.1
    lr: float = 1e-3
    n_epochs: int = 1000
    batch_size: int = 72
    grad_clip: float = 1.0
    l2_reg: float = 1e-5
    seed: int = 42

class ContextRNN(nn.Module):
    def __init__(self, config: RNNConfig):
        super().__init__()
        self.cfg = config
        N = config.n_neurons
        I = config.n_inputs

        self.J = nn.Parameter(torch.randn(N, N) / math.sqrt(N)) # random intiial normalised recurrent weights
        self.B = nn.Parameter(torch.randn(N, I) * 0.5) # input weights
        self.c_x = nn.Parameter(torch.zeros(N)) # offset curr initial 0

        self.w = nn.Parameter(torch.zeros(N))
        self.c_z = nn.Parameter(torch.zeros(1))

    def rhs(self, x: Tensor, u: Tensor) -> Tensor:
        r = torch.tanh(x)
        rec = torch.matmul(r, self.J.t())
        inp = torch.matmul(u, self.B.t())
        return (-x + rec + inp + self.c_x) / self.cfg.tau
        
    def readout(self, x:Tensor) -> Tensor:
        r = torch.tanh(x)
        return torch.matmul(r, self.w) + self.c_z

    def forward(
        self,
        inputs: Tensor,
        x_init: Optional[Tensor] = None,
        add_noise: bool = True,
    ) -> Tuple[Tensor, Tensor]:

        Batch, T, _ = inputs.shape
        device = inputs.device
        dt_sub = self.cfg.dt / self.cfg.n_sub
        alpha = dt_sub / self.cfg.tau
        noise_scale = self.cfg.noise_std * math.sqrt(alpha)

        if x_init is None:
            x = torch.zeros(Batch, self.cfg.n_neurons, device=device)

        else: 
            x = x_init.clone()

        x_traj: List[Tensor] = []
        z_traj: List[Tensor] = []

        for t in range(T):
            u_t = inputs[:, t, :]
            for _ in range(self.cfg.n_sub):
                dx_dt = self.rhs(x, u_t)
                if add_noise and self.cfg.noise_std > 0.0:
                    rho = noise_scale * torch.randn_like(x)
                else:
                    rho = 0.0
                x = x + dt_sub * dx_dt + rho

            x_traj.append(x)
            z_traj.append(self.readout(x))

        activations_x = torch.stack(x_traj, dim=1) 
        outputs = torch.stack(z_traj, dim=1)        
        return outputs, activations_x

def compute_loss(
    model: ContextRNN,
    outputs: Tensor,
    targets: Tensor,
    l2_reg: float = 1e-5,
) -> Tuple[Tensor, float]:
    loss_start = torch.mean(outputs[:, 0] ** 2)
    loss_end = torch.mean((outputs[:, -1] - targets) ** 2)
    reg_loss = l2_reg * (torch.sum(model.J ** 2) + torch.sum(model.B ** 2))
    total_loss = 0.5 * (loss_start + loss_end) + reg_loss

    with torch.no_grad():
        preds = torch.where(outputs[:, -1] >= 0.0, 1.0, -1.0)
        acc = float((preds == targets).float().mean().item())
    return total_loss, acc

def train_RNN(config: RNNConfig, generator: ManteTaskGenerator,
              save_dir:str = "checkpoints", fig_dir: str = "figures")-> Tuple[ContextRNN, Dict[str, List[float]]]:

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ContextRNN(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=config.n_epochs, eta_min=1e-4)

    history: Dict[str, List[float]] = {"loss": [], "accuracy": []}
    model.train()
    for epoch in range(1, config.n_epochs + 1):
        batch: TrialBatch = generator.generate_batch(
            batch_size=config.batch_size, shuffle=True
        )
        inputs = batch.inputs.to(device)
        targets = batch.targets.to(device)

        optimizer.zero_grad()
        outputs, _ = model(inputs, add_noise = True)
        loss, acc = compute_loss(model, outputs, targets, config.l2_reg)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
        optimizer.step()
        scheduler.step()

        history["loss"].append(float(loss.item()))
        history["accuracy"].append(acc)
        if epoch % 100 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{config.n_epochs} | "
                f"Loss: {loss.item():.4f} | Acc: {acc * 100:5.1f}%"
            )

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(save_dir) / "rnn.pt"
    torch.save({"config": config, "state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved trained weights to {ckpt_path}")

    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plot_training_diagnostics(model, generator, history, config, Path(fig_dir))
    return model, history

@torch.no_grad()
def plot_training_diagnostics(
    model: ContextRNN,
    generator: ManteTaskGenerator,
    history: Dict[str, List[float]],
    config: RNNConfig,
    fig_dir: Path,
) -> None:
    """Plots training loss/accuracy and psychometric curves across both contexts."""
    model.eval()
    device = next(model.parameters()).device

    # 1. Loss & Accuracy curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["loss"], color="#2563eb", lw=1.2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss")
    ax1.set_title("Training Loss")

    ax2.plot([a * 100 for a in history["accuracy"]], color="#16a34a", lw=1.2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(40, 105)
    ax2.set_title("Choice Accuracy")
    fig.tight_layout()
    fig.savefig(fig_dir / "rnn_training_curve.png", dpi=300)
    plt.close(fig)

    # 2. Psychometric curves (720 balanced trials = 10 repeats per condition)
    eval_batch = generator.generate_batch(batch_size=720, shuffle=False)
    outputs, _ = model(eval_batch.inputs.to(device), add_noise=True)
    choices = (outputs[:, -1].cpu().numpy() >= 0.0).astype(float)

    m_coh = np.array(eval_batch.metadata["motion_coh"])
    c_coh = np.array(eval_batch.metadata["colour_coh"])
    ctx = np.array(eval_batch.metadata["context"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, context_name, coh_arr, title in [
        (axes[0], "motion", m_coh, "Motion Context"),
        (axes[1], "colour", c_coh, "Colour Context"),
    ]:
        mask_ctx = ctx == context_name
        unique_cohs = np.unique(coh_arr)
        p_choice1 = [choices[mask_ctx & (coh_arr == c)].mean() for c in unique_cohs]
        ax.plot(unique_cohs, p_choice1, "o-", color="#2563eb", lw=2, label="Relevant")

        # Irrelevant modality check (should stay near 0.5)
        irrel_arr = c_coh if context_name == "motion" else m_coh
        unique_irrel = np.unique(irrel_arr)
        p_irrel = [choices[mask_ctx & (irrel_arr == c)].mean() for c in unique_irrel]
        ax.plot(unique_irrel, p_irrel, "s--", color="#dc2626", lw=1.5, label="Irrelevant")

        ax.axhline(0.5, color="gray", ls=":", alpha=0.6)
        ax.axvline(0.0, color="gray", ls=":", alpha=0.6)
        ax.set_xlabel("Signed Coherence")
        ax.set_title(title)
        ax.legend(framealpha=0.9)

    axes[0].set_ylabel("P(Choice 1)")
    fig.tight_layout()
    fig.savefig(fig_dir / "rnn_psychometric_curves.png", dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    task_cfg = TrialConfig(trial_duration=750.0, dt=10.0, sensory_noise_std=0.15)
    gen = ManteTaskGenerator(task_cfg, seed=42)
    rnn_cfg = RNNConfig()
    train_RNN(rnn_cfg, gen)