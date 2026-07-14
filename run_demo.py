"""Entry point for the minimal NN-EKF simulation demo."""

from __future__ import annotations

import argparse
import copy
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

from src.data_simulation import generate_simulated_encoder_data
from src.train_demo import build_model, set_demo_seed, train_minimal_demo


def parse_scalar(value: str) -> Any:
    """Parse a scalar value from the small demo YAML file."""
    value = value.strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if any(marker in value for marker in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_config_without_pyyaml(config_path: Path) -> dict[str, Any]:
    """Load the simple demo config when PyYAML is not installed."""
    config: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None

    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue

        indentation = len(raw_line) - len(raw_line.lstrip(" "))
        key, _, raw_value = raw_line.strip().partition(":")

        if indentation == 0 and not raw_value.strip():
            current_section = {}
            config[key] = current_section
        elif indentation == 0:
            current_section = None
            config[key] = parse_scalar(raw_value)
        elif current_section is not None:
            current_section[key] = parse_scalar(raw_value)

    return config


def load_config(config_path: Path) -> dict[str, Any]:
    """Load the YAML configuration for the demo run."""
    try:
        import yaml

        with config_path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
        if not isinstance(loaded, dict):
            raise ValueError("The demo configuration must contain a YAML mapping.")
        return loaded
    except ModuleNotFoundError:
        return load_config_without_pyyaml(config_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Run a small CPU-friendly smoke test without changing "
            "configs/demo_config.yaml."
        ),
    )
    return parser.parse_args()


def apply_quick_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Return an in-memory quick-run configuration."""
    quick_config = copy.deepcopy(config)
    quick_config["data"]["num_sequences"] = 2
    quick_config["data"]["sequence_length"] = min(
        int(quick_config["data"]["sequence_length"]),
        16,
    )
    quick_config["training"]["batch_size"] = 1
    quick_config["training"]["epochs"] = 1
    return quick_config


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    config = load_config(project_root / "configs" / "demo_config.yaml")
    if args.quick:
        config = apply_quick_overrides(config)
        print("Quick smoke-test mode enabled.")

    set_demo_seed(int(config["seed"]))

    print("Generating simulated encoder data...")
    corrupted_signals, ideal_signals, ideal_phases = generate_simulated_encoder_data(
        num_sequences=int(config["data"]["num_sequences"]),
        sequence_length=int(config["data"]["sequence_length"]),
        sampling_frequency=float(config["data"]["sampling_frequency"]),
        signal_frequency=float(config["data"]["signal_frequency"]),
        seed=int(config["seed"]),
    )

    model = build_model(config["model"])
    result = train_minimal_demo(
        model=model,
        corrupted_signals=corrupted_signals,
        ideal_signals=ideal_signals,
        ideal_phases=ideal_phases,
        training_config=config["training"],
        data_config=config["data"],
        seed=int(config["seed"]),
    )

    print("Demo evaluation:")
    print(f"MAE  = {result.metrics['MAE_deg']:.6f} deg")
    print(f"RMSE = {result.metrics['RMSE_deg']:.6f} deg")
    print(f"Max  = {result.metrics['Max_deg']:.6f} deg")


if __name__ == "__main__":
    main()
