from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import torch
from torch import Tensor
import random


@dataclass(frozen=True)
class TrialConfig:
    """Configuration for synthetic Mante et al. (2013) task trials."""
    trial_duration: float = 750.0  # in ms
    dt: float = 10.0               # in ms
    sensory_noise_std: float = 0.15

    @property
    def time_steps(self) -> int:
        """Number of discrete simulation time bins."""
        return int(self.trial_duration / self.dt)


@dataclass(frozen=True)
class TrialBatch:
    """Holds a generated batch of trials."""
    inputs: Tensor  # Shape: (batch_size, time_steps, 4) -> [u_m, u_c, ctx_m, ctx_c]
    targets: Tensor  # Shape: (batch_size,) -> Labels: +1.0 or -1.0
    metadata: Optional[Dict[str, Any]] = None  # Condition labels for dPCA grouping

    @property
    def batch_size(self) -> int:
        """Batch size direct from Tensor dimensions."""
        return self.inputs.shape[0]

    @property
    def time_steps(self) -> int:
        return self.inputs.shape[1]

    def __post_init__(self):
        """Validates tensor shapes upon instantiation."""
        if self.inputs.ndim != 3:
            raise ValueError(f"inputs must be 3D (B, T, 4), got {self.inputs.ndim}D")
        if self.inputs.shape[2] != 4:
            raise ValueError(f"inputs feature dim must be 4, got {self.inputs.shape[2]}")
        if self.inputs.shape[0] != self.targets.shape[0]:
            raise ValueError("inputs batch size must match targets batch size")


class ManteTaskGenerator:
    def __init__(self, config: TrialConfig, seed: Optional[int] = 10):
        self.cfg = config
        self.N = config.time_steps
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)

    def generate_stimulus_stream(self, mean_coherence: float, noise_std: float) -> Tensor:
        """Generates mean coherence drift plus Gaussian white noise."""
        noise = noise_std * torch.randn(self.N)
        return mean_coherence + noise

    def determine_choice(self, motion_coh: float, colour_coh: float, context: str) -> int:
        """Returns ground-truth choice (+1 or -1) based on active context."""
        if context == 'motion':
            return 1 if motion_coh > 0 else -1
        elif context == 'colour':
            return 1 if colour_coh > 0 else -1
        else:
            raise ValueError(f"Unknown context: {context}. Must be 'motion' or 'colour'")

    def generate_trial(self, motion_coh: float, colour_coh: float, context: str) -> TrialBatch:
        # 1. Sensory streams
        motion_stream = self.generate_stimulus_stream(motion_coh, self.cfg.sensory_noise_std)
        colour_stream = self.generate_stimulus_stream(colour_coh, self.cfg.sensory_noise_std)

        # 2. Context channels
        if context == 'motion':
            ctx_m = torch.ones(self.N)
            ctx_c = torch.zeros(self.N)
        elif context == 'colour':
            ctx_m = torch.zeros(self.N)
            ctx_c = torch.ones(self.N)
        else:
            raise ValueError(f"Unknown context: {context}. Must be 'motion' or 'colour'")

        # 3. Stack into (time_steps, 4) and add batch dim -> (1, time_steps, 4)
        trial_matrix = torch.stack([motion_stream, colour_stream, ctx_m, ctx_c], dim=-1)
        inputs_3d = trial_matrix.unsqueeze(0)

        # 4. Target label -> shape (1,)
        choice = self.determine_choice(motion_coh, colour_coh, context)
        targets = torch.tensor([choice], dtype=torch.float32)

        metadata = {
            "motion_coh": motion_coh,
            "colour_coh": colour_coh,
            "context": context
        }
        return TrialBatch(inputs=inputs_3d, targets=targets, metadata=metadata)

    def generate_batch(self, batch_size: int, shuffle: bool = True) -> TrialBatch:
        """Generates a batch drawn without replacement from shuffled rounds of the 72
        Mante et al. conditions. Each condition appears equally often only when
        batch_size is a multiple of 72; otherwise the final partial round is unbalanced."""
        # Monkey A calibrated thresholds
        motion_coherences = [-0.50, -0.15, -0.05, 0.05, 0.15, 0.50]
        colour_coherences = [-0.50, -0.18, -0.06, 0.06, 0.18, 0.50]
        contexts = ['motion', 'colour']

        all_conditions = [
            (m, c, ctx) for m in motion_coherences for c in colour_coherences for ctx in contexts
        ]

        deck = []
        while len(deck) < batch_size:
            shuffled_round = all_conditions.copy()
            if shuffle:
                random.shuffle(shuffled_round)
            deck.extend(shuffled_round)
        conditions = deck[:batch_size]


        # Shuffle condition presentation order to prevent consecutive label clustering

        batch_inputs: List[Tensor] = []
        batch_targets: List[Tensor] = []
        batch_meta: Dict[str, list] = {"motion_coh": [], "colour_coh": [], "context": []}

        for m_coh, c_coh, ctx in conditions:
            trial = self.generate_trial(m_coh, c_coh, ctx)
            batch_inputs.append(trial.inputs)
            batch_targets.append(trial.targets)
            batch_meta["motion_coh"].append(m_coh)
            batch_meta["colour_coh"].append(c_coh)
            batch_meta["context"].append(ctx)

        inputs_tensor = torch.cat(batch_inputs, dim=0)    # (batch_size, time_steps, 4) stacks them all
        targets_tensor = torch.cat(batch_targets, dim=0)  # (batch_size,)

        return TrialBatch(inputs=inputs_tensor, targets=targets_tensor, metadata=batch_meta)


if __name__ == '__main__':
    cfg = TrialConfig(trial_duration=750.0, dt=10.0, sensory_noise_std=0.15)
    gen = ManteTaskGenerator(cfg, seed=42)
    batch = gen.generate_batch(batch_size=32, shuffle=True)

    print("Batch inputs shape:", batch.inputs.shape)    # torch.Size([32, 75, 4])
    print("Batch targets shape:", batch.targets.shape)  # torch.Size([32])
    print("Sample target labels:", batch.targets[:5])   # e.g. tensor([ 1., -1.,  1., -1.,  1.])