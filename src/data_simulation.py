"""Simulation utilities for the minimal NN-EKF demonstration."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def generate_simulated_encoder_data(
    num_sequences: int,
    sequence_length: int,
    sampling_frequency: float,
    signal_frequency: float,
    seed: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Generate simulated sine/cosine encoder signals for the minimal demo.

    The generated data are only used to demonstrate the implementation flow of
    the NN-EKF framework. They do not represent the complete experimental
    dataset used in the manuscript.

    Non-ideal effects include amplitude imbalance, phase non-orthogonality,
    DC offset, third-order harmonic distortion, and Gaussian noise.

    Returns:
        corrupted_signals: Array with shape ``(num_sequences, sequence_length, 2)``.
        ideal_signals: Array with shape ``(num_sequences, sequence_length, 2)``.
        ideal_phases: Array with shape ``(num_sequences, sequence_length)``.
    """
    rng = np.random.default_rng(seed)
    time_axis = np.arange(sequence_length, dtype=np.float32) / float(sampling_frequency)
    ideal_phase = (2.0 * np.pi * signal_frequency * time_axis).astype(np.float32)
    ideal_signal = np.stack([np.sin(ideal_phase), np.cos(ideal_phase)], axis=-1)

    corrupted_signals: list[NDArray[np.float32]] = []
    ideal_signals: list[NDArray[np.float32]] = []
    ideal_phases: list[NDArray[np.float32]] = []

    for _ in range(num_sequences):
        amplitude_imbalance = rng.uniform(0.01, 0.05)
        phase_error = np.deg2rad(rng.uniform(0.1, 1.0))
        sine_offset, cosine_offset = rng.uniform(-0.05, 0.05, size=2)
        noise_std = rng.uniform(0.005, 0.02)
        harmonic_amplitude = rng.uniform(0.01, 0.05)

        sine_signal = (
            np.sin(ideal_phase + phase_error)
            + harmonic_amplitude * np.sin(3.0 * (ideal_phase + phase_error))
            + sine_offset
            + rng.normal(0.0, noise_std, size=sequence_length)
        )
        cosine_signal = (
            (1.0 + amplitude_imbalance) * np.cos(ideal_phase)
            + harmonic_amplitude * np.cos(3.0 * ideal_phase)
            + cosine_offset
            + rng.normal(0.0, noise_std, size=sequence_length)
        )

        corrupted_signals.append(np.stack([sine_signal, cosine_signal], axis=-1).astype(np.float32))
        ideal_signals.append(ideal_signal.astype(np.float32))
        ideal_phases.append(ideal_phase.astype(np.float32))

    return (
        np.stack(corrupted_signals, axis=0),
        np.stack(ideal_signals, axis=0),
        np.stack(ideal_phases, axis=0),
    )
