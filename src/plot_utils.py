import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root
from matplotlib.figure import Figure
from typing import Optional, List, Tuple
from dynamics import TwoPopulationAttractor, SimulationResult, AttractorConfig
from task import TrialConfig

class PhasePortraitVisualiser:
    def __init__(self, attractor: TwoPopulationAttractor, r_max: float = 1.0, grid_resolution: int = 30):
        self.attr = attractor
        arr = np.linspace(0.0, r_max, grid_resolution)
        self.r_span = arr
        self.R1, self.R2 = np.meshgrid(arr, arr)
        self.r_max = r_max

    def find_fixed_points(self, task_input: float = 0.0) -> List[Tuple[float, float, str]]:
        def system(r):
            dr1, dr2 = self.attr.derivative(float(r[0]), float(r[1]), task_input)
            return [dr1, dr2]

        def jacobian(r1, r2, eps=1e-5):
            f = lambda a, b: np.array(self.attr.derivative(a, b, task_input), dtype=float)
            d_dr1 = (f(r1 + eps, r2) - f(r1 - eps, r2)) / (2 * eps)
            d_dr2 = (f(r1, r2 + eps) - f(r1, r2 - eps)) / (2 * eps)
            return np.column_stack([d_dr1, d_dr2])   # J[i, j] = d f_i / d r_j

        guesses = [(0.8, 0.05), (0.05, 0.8), (0.15, 0.15)]
        fps = []
        for g in guesses:
            sol = root(system, g)
            if not sol.success:
                continue
            r1, r2 = float(sol.x[0]), float(sol.x[1])
            if np.abs(r1) < 1e-4:
                r1 = 0
            if np.abs(r2) < 1e-4:
                r2 = 0
            if not (0.0 <= r1 <= self.r_max and 0.0 <= r2 <= self.r_max):
                continue
            if any(np.allclose([r1, r2], [p[0], p[1]], atol=1e-2) for p in fps):
                continue
            J = jacobian(r1, r2)
            eig = np.linalg.eigvals(J).real
            if np.all(eig < 0.05):
                kind = 'stable'
            elif np.all(eig > -0.05):
                kind = 'unstable'
            else:
                kind = 'saddle'
            fps.append((r1, r2, kind))
        return fps

    def plot_phase_portrait(self, task_input: float, ax: Optional[plt.Axes] = None, trajectories: Optional[List[SimulationResult]] = None, title: Optional[str] = None) -> Figure:
        fig = ax.figure
        dr1_dt, dr2_dt = self.attr.derivative(self.R1, self.R2, task_input=task_input)
        ax.streamplot(self.r_span, self.r_span, dr1_dt, dr2_dt, density=1.2, color='lightgray')
        

        nullclines = self.attr.compute_nullclines(task_input=task_input)
        
        r1_null_x, r1_null_y = nullclines['r1_nullcline']
        r2_null_x, r2_null_y = nullclines['r2_nullcline']

        mask_r1 = (r1_null_y >= 0.0) & (r1_null_y <= self.r_max)
        mask_r2 = (r2_null_x >= 0.0) & (r2_null_x <= self.r_max)

        ax.plot(r1_null_x[mask_r1], r1_null_y[mask_r1], color='#2563eb', lw=2.5, label=r'$r_1$-nullcline ($\dot{r}_1=0$)')
        ax.plot(r2_null_x[mask_r2], r2_null_y[mask_r2], color='#dc2626', lw=2.5, label=r'$r_2$-nullcline ($\dot{r}_2=0$)')

        # Fixed points
        fps = self.find_fixed_points(task_input)
        for r1, r2, kind in fps:
            if kind == 'stable':
                ax.scatter(r1, r2, color='black', s=70, zorder=6,clip_on=False,
                           label='Attractor' if 'Attractor' not in ax.get_legend_handles_labels()[1] else "")
            elif kind == 'saddle':
                ax.scatter(r1, r2, facecolors='white', edgecolors='black', lw=2.0, s=70, zorder=6, clip_on=False,
                           label='Saddle Point' if 'Saddle Point' not in ax.get_legend_handles_labels()[1] else "")
            else:  # unstable node / repeller
                ax.scatter(r1, r2, color='gray', marker='^', s=70, zorder=6,clip_on=False,
                           label='Repeller' if 'Repeller' not in ax.get_legend_handles_labels()[1] else "")


        thresh =self.attr.cfg.decision_thresh
        ax.axvline(thresh, color='gray', ls='--', alpha=0.5, label=f'Threshold ({thresh})')
        ax.axhline(thresh, color='gray', ls='--', alpha=0.5)
        if trajectories is not None:
            for traj in trajectories:
                col = '#2563eb' if traj.choice == 1 else '#dc2626'
                ax.plot(traj.r1, traj.r2, color=col, lw=1.6, alpha=0.65)

        ax.scatter(0.1, 0.1, color='#7c3aed', s=55, zorder=7, label=r'Start $(r_0=0.1)$') # starting points
        ax.set_xlim(0, self.r_max)
        ax.set_ylim(0, self.r_max)
        ax.set_xlabel(r'Choice 1 Rate $r_1$', fontsize=11)
        ax.set_ylabel(r'Choice 2 Rate $r_2$', fontsize=11)
        ax.set_title(title or f'Phase Portrait (Input = {task_input:+.2f})', fontsize=12)
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
        ax.set_aspect('equal')

        return fig, ax

    def plot_bifurcation_comparison(self, 
        ambiguous_input: float = 0.0, 
        biased_input: float = 0.25, 
        n_trials: int = 8,
        save_path: Optional[str] = None
    ) -> Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

        tcfg = TrialConfig()
        amb_trajs = [self.attr.simulate_trial(np.full(tcfg.time_steps, ambiguous_input), dt=tcfg.dt)
                     for _ in range(n_trials)]
        self.plot_phase_portrait(task_input=ambiguous_input, trajectories=amb_trajs, title="Ambiguous Input ($u = 0.00$)\nSymmetric Bifurcation", ax=ax1)

        bias_trajs = [self.attr.simulate_trial(np.full(tcfg.time_steps, biased_input), dt=tcfg.dt)
            for _ in range(n_trials)]
        self.plot_phase_portrait(task_input=biased_input, trajectories=bias_trajs, title=f"Biased Input ($u = {biased_input:+.2f}$)\nAsymmetric Basin Selection", ax=ax2)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300)
        return fig


if __name__ == '__main__':
    # Initialise attractor model
    cfg = AttractorConfig(tau=10.0, w_self=1.2, w_cross=1.5, i_back=0.1, k_in=0.5, noise_std=0.005)
    attractor = TwoPopulationAttractor(cfg)

    # Initialise visualiser
    vis = PhasePortraitVisualiser(attractor=attractor)

    fig = vis.plot_bifurcation_comparison(
        ambiguous_input=0.0, 
        biased_input=0.05, 
        n_trials=10, 
        save_path="figures/phase_portrait_comparison.png"
    )
