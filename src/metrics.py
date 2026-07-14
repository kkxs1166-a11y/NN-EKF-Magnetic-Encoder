"""Evaluation metrics for phase-estimation demos."""

from __future__ import annotations

import numpy as np
import torch


def compute_angle_metrics(
    pred_phase: np.ndarray | torch.Tensor,
    true_phase: np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Compute MAE, RMSE, and maximum absolute phase error in degrees.

    Both inputs are expected to contain unwrapped phase trajectories in radians.
    The error is therefore computed directly rather than wrapped to ``[-pi, pi]``.
    This matches the phase-error definitions used in the manuscript and avoids
    hiding full-cycle tracking errors.
    """
    if isinstance(pred_phase, torch.Tensor):
        pred = pred_phase.detach().cpu().numpy()
    else:
        pred = np.asarray(pred_phase)

    if isinstance(true_phase, torch.Tensor):
        target = true_phase.detach().cpu().numpy()
    else:
        target = np.asarray(true_phase)

    if pred.shape != target.shape:
        raise ValueError(
            "pred_phase and true_phase must have the same shape, "
            f"but received {pred.shape} and {target.shape}."
        )

    error_degrees = np.rad2deg(np.abs(pred - target))

    return {
        "MAE_deg": float(np.mean(error_degrees)),
        "RMSE_deg": float(np.sqrt(np.mean(error_degrees**2))),
        "Max_deg": float(np.max(error_degrees)),
    }
