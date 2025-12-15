# SAC-based Energy Management System

This project implements a **Soft Actor-Critic (SAC)** reinforcement learning agent for optimal energy management in a microgrid system. The system integrates renewable energy sources (Wind and PV), a Battery Energy Storage System (BESS), and variable electrical loads. The goal is to minimize operational costs by intelligently scheduling battery charging and discharging.

## 📂 Project Structure

- **`SACMain.py`**: The main entry point for the project. It initializes the environment and agent, runs the training/testing loops, and handles logging/plotting.
- **`ConActSAC.py`**: Contains the implementation of the SAC algorithm, including the Actor and Critic neural networks and the Replay Buffer.
- **`env.py`**: Defines the custom environment simulating the microgrid. It handles data generation (Wind, PV, Load, Price) and system dynamics (Battery SoC).
- **`rlhelperfunction.py`**: Helper functions for the training process, evaluation, and result visualization.

## 🚀 Key Features

- **Deep Reinforcement Learning**: Uses Soft Actor-Critic (SAC), a state-of-the-art off-policy algorithm for continuous control.
- **Microgrid Simulation**:
  - **Renewables**: Stochastic generation of Wind and Photovoltaic (PV) power.
  - **Economics**: Dynamic electricity pricing and load modeling.
  - **Storage**: Detailed battery model with State of Charge (SoC) constraints and degradation costs.
- **Visualization**:
  - Integrated with **Weights & Biases (WandB)** for real-time experiment tracking.
  - Matplotlib generation of performance graphs (Rewards, SoC trajectories, Power balance).

## 🛠️ Requirements

The project requires Python 3 and the following libraries:

- `torch` (PyTorch)
- `numpy`
- `gym`
- `wandb` (Weights & Biases)
- `matplotlib`
- `pyyaml`
- `tqdm`

## ⚙️ Configuration

The project uses YAML configuration files (referenced in the code as `/config/config.yaml` and `/config/env.yaml`) to manage parameters:

- **RL Parameters**: Learning rates, batch size, buffer size, gamma, tau, etc.
- **System Parameters**: Battery capacity, max power, efficiency, initial SoC, cost coefficients, etc.

## ▶️ Usage

1. Ensure all dependencies are installed.
2. Make sure the configuration files are in the correct path (e.g., `./config/`).
3. Run the main script to start training:
