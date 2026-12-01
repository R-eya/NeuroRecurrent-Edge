from dataclasses import dataclass
from typing import Optional, Dict, Any
import torch
from torch import Tensor
import numpy as np

@dataclass(frozen=True)
class TrialConfig:
    """
    Configuration for synthetic Mante et al. (2013) task trials.
    """
    trial_duration: float = 750.0 # in ms
    dt: int = 10 # in ms
    sensory_noise_std: float = 0.15

    @property
    def time_steps(self) -> int:
        """"N.o. discrete simulation time bins. """
        return int(self.trial_duration / self.dt)


@dataclass(frozen=True)
class TrialBatch:
    """ Holds generated batch of trials. """
    inputs: Tensor # Shape: (batch_size, time_steps, 4) -> The 4 are [u_m, u_c, ctx_m, ctx_c]
    targets: Tensor
    metadata: Optional[Dict[str, Any]] = None # Optional condition for dPCA grouping

    @property
    def batch_size(self) -> int:
        """ Batch size direct from Tensor dimensions, i.e. n.o. trials. """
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
    def __init__(self, config: TrialConfig):
        self.cfg = config
        self.N = config.time_steps # timessteps
        self.seed: int = 10

    def generate_stimulus_stream(self, mean_coherence: float, noise_std: float) -> Tensor:
        """ Sensory streams in Mante consist of constant stream of the mean value."""
        noise = noise_std * torch.randn(self.N) # generates self.N random numbers from gaussian (0,1) in tensor
        stream = mean_coherence + noise
        return stream # a 1D tensor of shape (time_steps,)

    def determine_choice(self, motion_coh: float, colour_coh: float, context: str) -> int:
        """ Returns the correct choice based on relevant context """
        if context == 'motion':
            if motion_coh > 0:
                return 1
            return -1
        if colour_coh > 0:
            return 1
        return -1

    def generate_trial(self, motion_coh: float, colour_coh: float, context: str) -> TrialBatch:
        motion_stream = self.generate_stimulus_stream(mean_coherence=motion_coh, noise_std=self.cfg.sensory_noise_std)
        colour_stream = self.generate_stimulus_stream(mean_coherence=colour_coh, noise_std=self.cfg.sensory_noise_std)

        # Channel 1 is motion context, Channel 2 is Colour context
        # So if motion then the motion_ctx is a 1D tensor of 1s and the colour of 0s
        if context == 'motion':
            ctx_m = torch.ones(self.N)
            ctx_c = torch.zeros(self.N)
        elif context == 'colour':
            ctx_m = torch.zeros(self.N)
            ctx_c = torch.ones(self.N)
        else:
            raise ValueError(f"Unknown context: {context}. Must be 'motion' or 'colour'")

        # Now have 4 1D tensors (motion_stream, colour_stream, ctx_m, ctx_c)
        # Need to stack them
        trial_matrix = torch.stack([motion_stream, colour_stream, ctx_m, ctx_c], dim=-1) # Stacks them as colums 
        # i.e. like motion_stream, colour_stream, ctx_m, ctx_c arw the 'headings'
        inputs_3d = trial_matrix.unsqueeze(0) # Turns it into a 3D tensor i.e. this
        # is the first layer of the stack and now we can add more just like this on top
        # the shape is now (1, 3, 4)

        choice = self.determine_choice(motion_coh=motion_coh, colour_coh=colour_coh, context=context)
        targets = torch.tensor([choice], dtype=torch.float32) # warps scalar choice into 1d tensor (1,) so can be compared against
        # networks prediction
        metadata = {
        "motion_coh": [motion_coh],
        "colour_coh": [colour_coh],
        "context": [context]
        }
        # We store metadata as non-tensors for each trial so we can look back at it later
        
        return TrialBatch(inputs=inputs_3d, targets=targets, metadata=metadata)


    def generate_batch(self, batch_size: int) -> TrialBatch:
        """
        Coherences are calibrated to Monkey A's empirical psychophysical titration
        (Figure 1b & Supplementary Section 2.2). While synthetic channels share identical
        internal noise variance (sigma) by construction, adopting Monkey A's discrete 
        thresholds (motion: +/-5%, 15%, 50%; colour: +/-6%, 18%, 50%) preserves direct 
        alignment with experimental neurophysiology and tests network gating robustness 
        under slight inter-modal input gain asymmetry.
        """
        # Using standard mente et al. discrete coherence levels
        motion_coherences = [-0.50, -0.15, -0.05, 0.05, 0.15, 0.50]
        colour_coherences = [-0.50, -0.18, -0.06, 0.06, 0.18, 0.50]
        contexts = ['motion', 'colour']

        batch_inputs = []
        batch_targets = []
        batch_meta = {"motion_coh": [], "colour_coh": [], "context": []}

        # Doing it balaces i.e. all coherence combinations 
        all_conditions = [
                (m, c, ctx) for m in motion_coherences for c in colour_coherences for ctx in contexts
            ]
        conditions = [all_conditions[i % len(all_conditions)] for i in range(batch_size)]

        for m_coh, c_coh, ctx in conditions:
            trial = self.generate_trial(m_coh, c_coh, ctx)
            # trial.inputs is (1, time_steps, 4)
            batch_inputs.append(trial.inputs)
            batch_targets.append(trial.targets)
            batch_meta["motion_coh"].append(m_coh)
            batch_meta["colour_coh"].append(c_coh)
            batch_meta["context"].append(ctx)

        # Concatenate all (1, time_steps, 4) trials along dim=0 -> (batch_size, time_steps, 4)
        inputs_tensor = torch.cat(batch_inputs, dim=0)
        targets_tensor = torch.cat(batch_targets, dim=0)

        return TrialBatch(inputs=inputs_tensor, targets=targets_tensor, metadata=batch_meta)