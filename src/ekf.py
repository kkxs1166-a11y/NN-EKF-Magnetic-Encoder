"""Vectorized EKF phase estimation for corrected sine/cosine signals."""

from __future__ import annotations

import math

import torch


def run_vectorized_ekf(
    corrected_signals: torch.Tensor,
    measurement_scale: torch.Tensor,
    process_log_scale: torch.Tensor,
    sampling_frequency: float,
    nominal_frequency: float,
) -> torch.Tensor:
    """Run batched EKF phase estimation on corrected sine/cosine signals.

    Args:
        corrected_signals: Tensor with shape ``(batch, sequence_length, 2)``.
        measurement_scale: Positive measurement-noise scale with shape ``(batch,)``.
        process_log_scale: Base-10 process-noise log scale with shape ``(batch,)``.
        sampling_frequency: Sampling frequency in Hz.
        nominal_frequency: Nominal signal frequency in Hz.

    Returns:
        Unwrapped phase tensor with shape ``(batch, sequence_length)``.
    """
    device = corrected_signals.device
    dtype = corrected_signals.dtype
    batch_size, sequence_length, _ = corrected_signals.shape
    time_step = 1.0 / float(sampling_frequency)

    state = torch.zeros(batch_size, 3, sequence_length, device=device, dtype=dtype)
    state[:, 0, 0] = torch.atan2(corrected_signals[:, 0, 0], corrected_signals[:, 0, 1])
    state[:, 1, 0] = 2.0 * math.pi * float(nominal_frequency)

    covariance = torch.diag(
        torch.tensor([0.01, 0.1, 0.01], device=device, dtype=dtype)
    ).unsqueeze(0).repeat(batch_size, 1, 1)

    process_scale = torch.pow(torch.tensor(10.0, device=device, dtype=dtype), process_log_scale)
    process_noise = torch.diag_embed(
        torch.stack([process_scale, process_scale, process_scale], dim=1)
    )
    measurement_noise = torch.diag_embed(
        torch.stack([measurement_scale, measurement_scale], dim=1)
    )

    transition_matrix = torch.tensor(
        [[1.0, time_step, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    identity = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)

    for step in range(1, sequence_length):
        predicted_state = transition_matrix @ state[:, :, step - 1].unsqueeze(-1)
        predicted_covariance = transition_matrix @ covariance @ transition_matrix.T + process_noise

        predicted_phase = predicted_state[:, 0, 0]
        predicted_cosine = torch.cos(predicted_phase)
        predicted_sine = torch.sin(predicted_phase)

        jacobian = torch.zeros(batch_size, 2, 3, device=device, dtype=dtype)
        jacobian[:, 0, 0] = predicted_cosine
        jacobian[:, 1, 0] = -predicted_sine

        innovation_covariance = (
            jacobian @ predicted_covariance @ jacobian.transpose(1, 2) + measurement_noise
        )
        s00 = innovation_covariance[:, 0, 0]
        s01 = innovation_covariance[:, 0, 1]
        s10 = innovation_covariance[:, 1, 0]
        s11 = innovation_covariance[:, 1, 1]
        determinant = s00 * s11 - s01 * s10
        inverse_determinant = 1.0 / (determinant + 1e-12)

        inverse_innovation = torch.zeros_like(innovation_covariance)
        inverse_innovation[:, 0, 0] = s11 * inverse_determinant
        inverse_innovation[:, 0, 1] = -s01 * inverse_determinant
        inverse_innovation[:, 1, 0] = -s10 * inverse_determinant
        inverse_innovation[:, 1, 1] = s00 * inverse_determinant

        kalman_gain = predicted_covariance @ jacobian.transpose(1, 2) @ inverse_innovation
        measurement = corrected_signals[:, step, :].unsqueeze(-1)
        observation = torch.stack([predicted_sine, predicted_cosine], dim=1).unsqueeze(-1)

        state[:, :, step] = (
            predicted_state + kalman_gain @ (measurement - observation)
        ).squeeze(-1)
        covariance = (identity - kalman_gain @ jacobian) @ predicted_covariance

    phase_difference = state[:, 0, 1:] - state[:, 0, :-1]
    unwrap_adjustment = ((phase_difference > math.pi) * (-2.0 * math.pi)) + (
        (phase_difference < -math.pi) * (2.0 * math.pi)
    )
    unwrapped_phase = state[:, 0, :].clone()
    unwrapped_phase[:, 1:] += torch.cumsum(unwrap_adjustment, dim=1)
    return unwrapped_phase
