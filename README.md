# GPU-Accelerated Reinforcement Learning for Finance

**Author: Dr. Supreeth Mysore**

A comprehensive framework for applying reinforcement learning to financial decision-making using NVIDIA H100 GPU acceleration. This repository implements state-of-the-art RL algorithms for portfolio management, trading, and market making.

## Overview

Reinforcement learning transforms how we approach financial optimization problems by enabling:

- **Adaptive Trading Strategies** that learn from market dynamics
- **Optimal Execution** algorithms that minimize market impact
- **Portfolio Rebalancing** with transaction cost awareness
- **Market Making** with inventory risk management
- **Risk-Aware Decision Making** through distributional RL

## Key Features

### 1. Value-Based Methods
- Deep Q-Networks (DQN) with experience replay
- Double DQN for reduced overestimation
- Dueling DQN architecture
- Prioritized experience replay

### 2. Policy Gradient Methods
- REINFORCE with baseline
- Actor-Critic algorithms
- Proximal Policy Optimization (PPO)
- Soft Actor-Critic (SAC)

### 3. Model-Based RL
- World models for financial markets
- Model predictive control
- Dyna-style planning
- Ensemble dynamics models

### 4. Multi-Agent Systems
- Multi-agent trading environments
- Competitive market making
- Cooperative portfolio management
- Nash equilibrium learning

### 5. Financial Environments
- OpenAI Gym-compatible interfaces
- Realistic market simulation
- Order book dynamics
- Transaction cost modeling

## Hardware Requirements

- NVIDIA H100 80GB HBM3 (recommended)
- Multi-GPU setup for parallel environment execution
- 128GB+ system RAM
- Fast storage for experience replay

## Software Dependencies

```yaml
name: gpu_rl_finance
channels:
  - rapidsai
  - nvidia
  - conda-forge
  - pytorch
dependencies:
  - python=3.11
  - cudatoolkit=12.2
  - pytorch=2.2
  - pytorch-cuda=12.1
  - cupy=13.0
  - gymnasium=0.29
  - stable-baselines3=2.2
  - ray=2.9
  - tianshou=0.5
  - tensorboard=2.15
  - wandb=0.16
  - optuna=3.5
  - pandas=2.1
  - numpy=1.26
  - matplotlib=3.8
  - plotly=5.18
```

## Installation

```bash
git clone https://github.com/drmysore/gpu-reinforcement-learning-finance.git
cd gpu-reinforcement-learning-finance
conda env create -f environment.yml
conda activate gpu_rl_finance
```

## Repository Structure

```
gpu-reinforcement-learning-finance/
├── README.md
├── environment.yml
├── notebooks/
│   ├── 01_rl_fundamentals.ipynb
│   ├── 02_dqn_trading.ipynb
│   ├── 03_policy_gradients.ipynb
│   ├── 04_ppo_portfolio.ipynb
│   ├── 05_sac_market_making.ipynb
│   ├── 06_multi_agent.ipynb
│   ├── 07_model_based_rl.ipynb
│   └── 08_deployment.ipynb
├── src/
│   ├── environments/
│   │   ├── trading_env.py
│   │   ├── portfolio_env.py
│   │   ├── market_making_env.py
│   │   └── order_book_env.py
│   ├── agents/
│   │   ├── dqn.py
│   │   ├── ppo.py
│   │   ├── sac.py
│   │   └── td3.py
│   ├── networks/
│   │   ├── mlp.py
│   │   ├── lstm.py
│   │   └── transformer.py
│   └── utils/
│       ├── replay_buffer.py
│       └── metrics.py
├── configs/
└── tests/
```

## Performance Benchmarks

Training benchmarks on NVIDIA H100:

| Algorithm | Environment Steps/sec | Training Episodes | Total Time |
|-----------|----------------------|-------------------|------------|
| DQN | 45,000 | 10,000 | 8 min |
| PPO | 120,000 | 10,000 | 4 min |
| SAC | 35,000 | 10,000 | 12 min |
| Multi-Agent (8) | 280,000 | 10,000 | 6 min |

## Quick Start Example

```python
import torch
from src.environments import TradingEnv
from src.agents import PPOAgent

# Create GPU-accelerated trading environment
env = TradingEnv(
    data_path='data/market_data.parquet',
    initial_capital=1_000_000,
    transaction_cost=0.001,
    device='cuda'
)

# Initialize PPO agent
agent = PPOAgent(
    state_dim=env.observation_space.shape[0],
    action_dim=env.action_space.n,
    hidden_dims=[256, 256],
    lr=3e-4,
    device='cuda'
)

# Train agent
for episode in range(10000):
    state = env.reset()
    done = False
    episode_reward = 0

    while not done:
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)
        agent.store_transition(state, action, reward, next_state, done)
        state = next_state
        episode_reward += reward

    agent.update()

    if episode % 100 == 0:
        print(f"Episode {episode}, Reward: {episode_reward:.2f}")
```

## Trading Environment Features

```python
from src.environments import TradingEnv

env = TradingEnv(
    # Data configuration
    data_path='data/prices.parquet',
    features=['returns', 'volume', 'volatility'],

    # Trading parameters
    initial_capital=1_000_000,
    transaction_cost=0.001,
    slippage=0.0001,

    # Position limits
    max_position=1.0,
    allow_short=True,

    # Reward shaping
    reward_type='sharpe',  # 'returns', 'sharpe', 'sortino'
    risk_penalty=0.01,

    # GPU acceleration
    device='cuda'
)
```

## Advanced Features

### Parallel Environment Execution

```python
from src.environments import VectorTradingEnv

# Run 1024 environments in parallel on GPU
vec_env = VectorTradingEnv(
    n_envs=1024,
    data_path='data/prices.parquet',
    device='cuda'
)

# Batch inference
states = vec_env.reset()
actions = agent.select_actions_batch(states)
next_states, rewards, dones, infos = vec_env.step(actions)
```

### Distributional RL for Risk

```python
from src.agents import DistributionalDQN

# Quantile regression for risk-aware trading
agent = DistributionalDQN(
    state_dim=state_dim,
    action_dim=action_dim,
    n_quantiles=51,
    risk_distortion='cvar',  # CVaR risk measure
    alpha=0.05  # 5% tail
)
```

## Research Applications

1. **Optimal Execution** - Minimize market impact with RL
2. **Portfolio Optimization** - Learn dynamic rebalancing
3. **Market Making** - Optimal bid-ask spread learning
4. **Pairs Trading** - RL for statistical arbitrage
5. **Risk Management** - Distributional RL for tail risk

## Citation

```bibtex
@misc{mysore2024gpurlfinance,
  author = {Mysore, Supreeth},
  title = {GPU-Accelerated Reinforcement Learning for Finance},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/drmysore/gpu-reinforcement-learning-finance}
}
```

## License

MIT License

Copyright (c) 2024 Dr. Supreeth Mysore

## Contact

- Author: Dr. Supreeth Mysore
- GitHub: [@drmysore](https://github.com/drmysore)
