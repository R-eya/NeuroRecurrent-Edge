import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Optional, List
from dynamics import TwoPopulationAttractor
from dynamics import SimulationResult

class PhasePortraitVisualilser:
    def __init__(self, attractor: TwoPopulationAttractor, r_max: float = 1.0, grid_resolution: int = 30):
        self.attr = attractor
        arr = np.linspace(0.0, r_max, grid_resolution)
        self.r_span = arr
        self.R1, self.R2 = np.meshgrid(arr, arr)

    def plot_phase_portrait(self, task_input: float, trajectories: Optional[List[SimulationResult]] = None, title: Optional[str] = None, save_path: Optional[str] = None) -> Figure:
        dr1_dt, dr2_dt = self.attr.derivative(self.R1, self.R2, task_input=task_input)
        fig, ax = plt.subplot()
        ax.streamplot(self.R1, self.R2, dr1_dt, dr2_dt, density=1.2, color='lightgray')
        

        nullclines = self.attr.compute_nullclines(task_input=task_input)
        ax.plot(*nullclines['r1_nullcline'])
        ax.plot(*nullclines['r2_nullcline'])
        # Show fixed points as circles???
        if trajectories is not None:
            for traj in trajectories:
                ax.plot(traj.r1, traj.r2)

        