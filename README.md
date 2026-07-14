# NN-EKF Framework for Magnetic Encoder Error Compensation

This repository provides a minimal simulation-based implementation of the
NN-EKF framework for magnetic encoder error compensation. It is intended to
illustrate the basic implementation workflow of the proposed method.

## Main Contents

- Simulation of non-ideal sine/cosine encoder signals
- CNN-Transformer-based signal reconstruction
- Physical constraint processing
- Adaptive EKF noise-parameter prediction
- Differentiable EKF phase estimation
- Uncertainty-weighted multi-task training
- MAE, RMSE, and maximum-error evaluation

Related measured data are available from the corresponding author upon
reasonable request.

## Requirements

Python 3.10 or later is required.

Install the dependencies using:

```bash
pip install -r requirements.txt

Project Structure
NN-EKF-Magnetic-Encoder-Demo/
├── README.md
├── requirements.txt
├── pyproject.toml
├── run_demo.py
├── configs/
│   └── demo_config.yaml
└── src/
    ├── __init__.py
    ├── data_simulation.py
    ├── model.py
    ├── ekf.py
    ├── metrics.py
    └── train_demo.py
Running the Code

Run the demonstration using the default configuration:

python run_demo.py

The training process includes EKF recursion and backpropagation and may
require additional execution time when running on a CPU.