"""Lightweight training loop for the minimal NN-EKF demonstration."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm.auto import tqdm

from .ekf import run_vectorized_ekf
from .metrics import compute_angle_metrics
from .model import NNEKFHybridModel


class SignalPhaseDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Tensor dataset for corrupted signals, ideal signals, and phases."""

    def __init__(
        self,
        corrupted_signals: np.ndarray,
        ideal_signals: np.ndarray,
        ideal_phases: np.ndarray,
    ) -> None:
        self.corrupted_signals = torch.as_tensor(corrupted_signals, dtype=torch.float32)
        self.ideal_signals = torch.as_tensor(ideal_signals, dtype=torch.float32)
        self.ideal_phases = torch.as_tensor(ideal_phases, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.corrupted_signals.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.corrupted_signals[index], self.ideal_signals[index], self.ideal_phases[index]


@dataclass(frozen=True)
class DemoResult:
    """Container for demo training outputs."""

    train_losses: list[float]
    metrics: dict[str, float]


def set_demo_seed(seed: int) -> None:
    """Set random seeds used by the demonstration."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_config: dict[str, Any]) -> NNEKFHybridModel:
    """Build the minimal NN-EKF hybrid model from the demo configuration."""
    return NNEKFHybridModel(
        d_model=int(model_config["d_model"]),
        transformer_layers=int(model_config["transformer_layers"]),
        attention_heads=int(model_config["attention_heads"]),
        dropout=float(model_config["dropout"]),
    )


def _uncertainty_weighted_multitask_loss(
    corrected_signal: torch.Tensor,
    ideal_signal: torch.Tensor,
    estimated_phase: torch.Tensor,
    ideal_phase: torch.Tensor,
    reconstruction_log_variance: torch.Tensor,
    phase_log_variance: torch.Tensor,
) -> torch.Tensor:
    """Compute the uncertainty-weighted reconstruction and phase losses.

    The reconstruction and phase errors are first reduced per sequence. The
    sequence-level losses are then weighted using the predicted log variances,
    matching the multi-task objective described in the manuscript.
    """
    reconstruction_error = torch.mean(
        (corrected_signal - ideal_signal) ** 2,
        dim=(1, 2),
    )
    phase_error = torch.mean(
        (estimated_phase - ideal_phase) ** 2,
        dim=1,
    )

    weighted_reconstruction = (
        torch.exp(-reconstruction_log_variance) * reconstruction_error
        + reconstruction_log_variance
    )
    weighted_phase = torch.exp(-phase_log_variance) * phase_error + phase_log_variance

    return torch.mean(weighted_reconstruction + weighted_phase)


def train_minimal_demo(
    model: NNEKFHybridModel,
    corrupted_signals: np.ndarray,
    ideal_signals: np.ndarray,
    ideal_phases: np.ndarray,
    training_config: dict[str, Any],
    data_config: dict[str, Any],
    seed: int,
) -> DemoResult:
    """Run a short training loop and evaluate the NN-EKF demo.

    This is a method demonstration only. It is not the complete training setup
    used for manuscript experiments and does not save model weights.
    """
    dataset = SignalPhaseDataset(corrupted_signals, ideal_signals, ideal_phases)
    if len(dataset) < 2:
        raise ValueError("The demo requires at least two sequences.")

    validation_size = max(1, int(0.15 * len(dataset)))
    training_size = len(dataset) - validation_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, validation_dataset = random_split(
        dataset,
        [training_size, validation_size],
        generator=generator,
    )

    batch_size = int(training_config["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    epochs = int(training_config["epochs"])
    train_losses: list[float] = []

    print("Training minimal NN-EKF demo...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}",
            unit="batch",
            leave=False,
        )

        for corrupted_batch, ideal_signal_batch, ideal_phase_batch in progress:
            corrupted_batch = corrupted_batch.to(device)
            ideal_signal_batch = ideal_signal_batch.to(device)
            ideal_phase_batch = ideal_phase_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            (
                corrected_signal,
                measurement_scale,
                process_log_scale,
                reconstruction_log_variance,
                phase_log_variance,
            ) = model(corrupted_batch)

            ekf_phase = run_vectorized_ekf(
                corrected_signal,
                measurement_scale,
                process_log_scale,
                sampling_frequency=float(data_config["sampling_frequency"]),
                nominal_frequency=float(data_config["signal_frequency"]),
            )

            loss = _uncertainty_weighted_multitask_loss(
                corrected_signal=corrected_signal,
                ideal_signal=ideal_signal_batch,
                estimated_phase=ekf_phase,
                ideal_phase=ideal_phase_batch,
                reconstruction_log_variance=reconstruction_log_variance,
                phase_log_variance=phase_log_variance,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss encountered during demo training.")

            loss.backward()
            optimizer.step()

            batch_loss = float(loss.detach().cpu())
            total_loss += batch_loss
            progress.set_postfix(loss=f"{batch_loss:.4f}")

        average_loss = total_loss / max(1, len(train_loader))
        train_losses.append(average_loss)
        print(f"Epoch {epoch + 1}/{epochs} | train loss: {average_loss:.6f}")

    model.eval()
    predicted_phases: list[torch.Tensor] = []
    target_phases: list[torch.Tensor] = []
    with torch.no_grad():
        for corrupted_batch, _, ideal_phase_batch in validation_loader:
            corrupted_batch = corrupted_batch.to(device)
            corrected_signal, measurement_scale, process_log_scale, _, _ = model(
                corrupted_batch
            )
            ekf_phase = run_vectorized_ekf(
                corrected_signal,
                measurement_scale,
                process_log_scale,
                sampling_frequency=float(data_config["sampling_frequency"]),
                nominal_frequency=float(data_config["signal_frequency"]),
            )
            predicted_phases.append(ekf_phase.cpu())
            target_phases.append(ideal_phase_batch)

    metrics = compute_angle_metrics(
        torch.cat(predicted_phases, dim=0),
        torch.cat(target_phases, dim=0),
    )
    return DemoResult(train_losses=train_losses, metrics=metrics)
