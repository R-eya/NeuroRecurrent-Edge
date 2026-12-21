from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import torch
from rnn_model import ContextRNN
from task import ManteTaskGenerator, TrialConfig

def compute_condition_averages(
    activations: np.ndarray,
    metadata: Dict[str, list],
    choices: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:

    m_arr = np.asarray(metadata["motion_coh"], dtype=float)
    c_arr = np.asarray(metadata["colour_coh"], dtype=float)
    ctx_arr = np.asarray(metadata["context"])

    unique_m = np.unique(m_arr)
    unique_c = np.unique(c_arr)
    unique_ctx = ["motion", "colour"]

    means, labels_m, labels_c, labels_ctx, labels_choice = [], [], [], [], []
    for ctx in unique_ctx:
        for m in unique_m:
            for c in unique_c:
                mask = (ctx_arr == ctx) & (m_arr == m) & (c_arr == c)
                if not np.any(mask):
                    continue
                means.append(activations[mask].mean(axis=0))
                labels_m.append(m)
                labels_c.append(c)
                labels_ctx.append(1.0 if ctx == "motion" else -1.0)
                labels_choice.append(float(np.mean(choices[mask])))

    condition_means = np.stack(means, axis=0)  # (C, T, N)
    condition_labels = {
        "motion_coh": np.array(labels_m),
        "colour_coh": np.array(labels_c),
        "context": np.array(labels_ctx),
        "choice": np.array(labels_choice),
    }
    return condition_means, condition_labels


def fit_task_axes(
    condition_means: np.ndarray,
    condition_labels: Dict[str, np.ndarray],
    n_pcs: int = 12,
) -> Dict[str, np.ndarray]:

    C, T, N = condition_means.shape

    


