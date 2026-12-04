from dataclasses import dataclass
import torch
import numpy as np
from torch import Tensor
from typing import Optional, Tuple, List, Dict
from task import TrialBatch

@dataclass(frozen=True)
class AttractorConfig:
    tau: float = 10 # membrane time const in ms - Mante et al us 10ms (see supp infor sec 7.2)
    w_self: float = 1.2 # reccurrent self excitation weights
    w_cross: float = 1.5 # Cross-inhibitory weights, mus be higher than self for a winner decision in competetion dynamics
    i_back: float = 0.1 # background current
    k_in: float = 0.5
    noise_std: float = 0.5
    decision_thresh: float = 0.7

@dataclass(frozen=True)
class SimulationResult:
    time: Tensor
    r1: Tensor # traj of choice 1
    r2: Tensor # choice 2
    choice: int # the result
    reaction_time: Optional[float]

class TwoPopulationAttractor:
    def __init__(self, config: AttractorConfig):
        self.cfg = config

    def activation(self, synaptic_drive:float | np.ndarray) -> float | np.ndarray:
        """ Converts synaptic currents into firing rates. """
        return np.maximum(0.0, np.tanh(synaptic_drive))

    def derivative(self, r1:float | np.ndarray, r2: float | np.ndarray, task_input: float | np.ndarray) -> Tuple:
        """Derivatives of r1 and r2 trajectories"""
        I_1 = self.cfg.w_self*r1 - self.cfg.w_cross*r2 + self.cfg.i_back + self.cfg.k_in*task_input
        I_2 = self.cfg.w_self*r2 - self.cfg.w_cross*r1 + self.cfg.i_back - self.cfg.k_in*task_input
        dr1_dt, dr2_dt = (-r1 + self.activation(I_1)) / self.cfg.tau, (-r2 + self.activation(I_2)) / self.cfg.tau
        return dr1_dt, dr2_dt

    def step_euler_maruyama(self, r1: float, r2: float, task_input: float, dt: float) -> Tuple[float, float]:
        dr1_dt, dr2_dt = self.derivative(r1, r2, task_input)
        dw1, dw2 = np.random.normal(0,1, size = 2)
        noise_scale = self.cfg.noise_std*np.sqrt(dt)
        r1_new, r2_new = r1 + (dr1_dt*dt) + (noise_scale*dw1), r2 + (dr2_dt*dt) + (noise_scale*dw2)
        max(0.0, float(r1_new)), max(0.0, float(r2_new))

    def simulate_trial(self, input_stream: np.ndarray | Tensor, dt: float = 10.0, r_init: Tuple[float, float] = (0.1, 0.1)) -> SimulationResult:
        
        if isinstance(input_stream, Tensor):
            inputs = input_stream.detach().cpu().numpy() # parallel procc for tensor
        else:
            inputs = np.asarray(input_stream)
         
        n_steps = len(input_stream)
        time = np.arange(n_steps) * dt

        r1, r2 = np.zeros(n_steps), np.zeros(n_steps)
        r1[0], r2[0] = r_init[0], r_init[1]

        choice = 0
        reaction_time: Optional[float] = None
        for t in range(n_steps - 1):
            r1_next, r2_next = self.step_euler_maruyama(r1=r1[t], r2=r2[t], task_input=float(inputs[t]), dt=dt)
            r1[t + 1], r2[t + 1] = r1_next, r2_next

            if choice == 0:
                if r1_next >= self.cfg.decision_thresh:
                    choice = 1
                    reaction_time = float((t + 1) * dt)
                elif r2_next >= self.cfg.decision_thresh:
                    choice = -1
                    reaction_time = float((t + 1) * dt)

        # if decision not made over threshold then jsut represent
        # furthest pooled...
        if choice == 0:
            choice = 1 if r1[-1] > r2[-1] else -1

        # Put it into to data container
        return SimulationResult(time=time, r1=r1, r2=r2, choice=choice, reaction_time=reaction_time)       

    def simulate_from_batch(self, batch: TrialBatch, dt: float = 10.0, r_init: Tuple[float, float] = (0.1, 0.1)) -> List[SimulationResult]:
        results: List[SimulationResult] = []
        for input in batch.inputs:
            is_motion = bool(input[0, 2] > 0.5)
            if is_motion: #motion
                channel = input[:, 0] # motion input stream
            else:
                channel = input[:, 1] # comour input stream
            res = self.simulate_trial(channel, dt=dt, )
            results.append(res)

        return results

    def compute_nullclines(self, r_span: Tuple[float, float] = (0.01, 0.95), n_points: int = 200, task_input: float = 0.0) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:

        r_ran = np.linspace(r_span[0], r_span[1], n_points)

        # solve for dr1_dt = 0 
        # dr1_dt, dr2_dt = (-r1 + self.activation(I_1)) / self.cfg.tau, (-r2 + self.activation(I_2)) / self.cfg.tau
        # Set equal to 0 and solve for 
        r2_nullcline = (1/self.cfg.w_cross)*(self.cfg.w_self*r_ran - np.arctanh(r_ran) + self.cfg.i_back + self.cfg.k_in*task_input)
        r1_nullcline = (1/self.cfg.w_cross)*(self.cfg.w_self*r_ran - np.arctanh(r_ran) + self.cfg.i_back - self.cfg.k_in*task_input)
        return {"r1_nullcline": (r_span, r2_nullcline), "r2_nullcline": (r_span, r1_nullcline)}