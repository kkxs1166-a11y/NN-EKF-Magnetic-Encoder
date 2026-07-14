"""Neural network components for the minimal NN-EKF demonstration."""

from __future__ import annotations

import torch
from torch import nn


class PhysicalConstraintLayer(nn.Module):
    """Apply lightweight amplitude normalization and temporal smoothing."""

    def __init__(self, smoothing_strength: float = 0.1) -> None:
        super().__init__()
        self.smoothing_strength = smoothing_strength

    def forward(
        self,
        corrected_signal: torch.Tensor,
        original_signal: torch.Tensor,
    ) -> torch.Tensor:
        del original_signal
        amplitude = torch.sqrt(torch.sum(corrected_signal**2, dim=-1) + 1e-8)
        amplitude_factor = torch.clamp(1.0 / amplitude, min=0.8, max=1.2)
        constrained_signal = corrected_signal * amplitude_factor.unsqueeze(-1)

        if constrained_signal.shape[1] > 1:
            difference = constrained_signal[:, 1:, :] - constrained_signal[:, :-1, :]
            smoothed_tail = constrained_signal[:, 1:, :] - self.smoothing_strength * difference
            constrained_signal = torch.cat([constrained_signal[:, 0:1, :], smoothed_tail], dim=1)

        return constrained_signal


class SequenceEncoderNet(nn.Module):
    """CNN-Transformer encoder for local and global signal reconstruction."""

    def __init__(
        self,
        d_model: int = 128,
        transformer_layers: int = 2,
        attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=attention_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.projection_head = nn.Sequential(
            nn.Linear(d_model, max(32, d_model // 2)),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(max(32, d_model // 2), 2),
        )
        self.constraint_layer = PhysicalConstraintLayer()

    def forward(self, input_signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local_features = self.feature_extractor(input_signal.transpose(1, 2)).transpose(1, 2)
        global_features = self.transformer(local_features)
        reconstructed_signal = self.projection_head(global_features)
        corrected_signal = self.constraint_layer(reconstructed_signal, input_signal)
        return corrected_signal, global_features


class ParameterHead(nn.Module):
    """Predict adaptive EKF noise-related parameters from encoded features."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        sequence_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled_features = torch.mean(sequence_features, dim=1)
        raw_params = self.network(pooled_features)
        measurement_scale = torch.sigmoid(raw_params[:, 0]) * 2.0 + 0.01
        process_log_scale = -8.0 - torch.sigmoid(raw_params[:, 1]) * 4.0
        reconstruction_log_variance = raw_params[:, 2]
        phase_log_variance = raw_params[:, 3]
        return (
            measurement_scale,
            process_log_scale,
            reconstruction_log_variance,
            phase_log_variance,
        )


class NNEKFHybridModel(nn.Module):
    """Minimal hybrid model combining reconstruction and EKF parameter prediction."""

    def __init__(
        self,
        d_model: int = 128,
        transformer_layers: int = 2,
        attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = SequenceEncoderNet(
            d_model=d_model,
            transformer_layers=transformer_layers,
            attention_heads=attention_heads,
            dropout=dropout,
        )
        self.parameter_head = ParameterHead(input_dim=d_model)

    def forward(
        self,
        input_signal: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        corrected_signal, sequence_features = self.encoder(input_signal)
        (
            measurement_scale,
            process_log_scale,
            reconstruction_log_variance,
            phase_log_variance,
        ) = self.parameter_head(sequence_features)
        return (
            corrected_signal,
            measurement_scale,
            process_log_scale,
            reconstruction_log_variance,
            phase_log_variance,
        )
